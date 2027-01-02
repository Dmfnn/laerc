"""Builds a large pretraining corpus as independent shards, resumable across sessions.

Every shard continues the source streams exactly where the previous one stopped. The
position of each stream and the hashes of all written documents are committed only after
the shard file is complete, so an interrupted session loses at most one shard.
"""
from array import array
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import multiprocessing
import os
import shutil
import subprocess
import time

from .hub import HubDataset
from .text import StrictDocumentFilter, clean


@dataclass(frozen=True)
class LargeSource:
    name: str
    weight: float  # share of the tokens
    repo: str
    config: str
    language: str
    bytes_per_token: float
    min_chars: int = 300


LARGE_PRETRAIN = (
    LargeSource('ru_web', 0.42, 'HuggingFaceFW/fineweb-2', 'rus_Cyrl', 'ru', 3.8),
    LargeSource('ru_wikipedia', 0.08, 'wikimedia/wikipedia', '20231101.ru', 'ru', 3.8),
    LargeSource('en_educational', 0.38, 'HuggingFaceFW/fineweb-edu', None, 'en', 4.2),
    LargeSource('en_wikipedia', 0.10, 'wikimedia/wikipedia', '20231101.en', 'en', 4.2),
    LargeSource('en_stories', 0.02, 'roneneldan/TinyStories', None, 'en', 4.0, min_chars=200),
)

# More text than strictly needed, so that the corpus builder never has to repeat a source.
_SURPLUS = 1.12


def _digest(text):
    return int.from_bytes(hashlib.blake2b(text.encode('utf-8'), digest_size=8).digest(), 'little')


def _read_hashes(path):
    hashes = array('Q')
    if path.is_file():
        hashes.frombytes(path.read_bytes())
    return hashes


def collect(source, position, byte_budget, output, seen_path):
    """Worker process: writes documents of one source and returns where its stream stopped."""
    stream = HubDataset(source.repo, source.config).stream()
    if position is not None:
        stream.load_state_dict(position)
    quality = StrictDocumentFilter(source.language, source.min_chars)
    seen = set(_read_hashes(seen_path))
    added = array('Q')
    written = 0
    with output.open('w', encoding='utf-8', newline='\n') as handle:
        for row in stream:
            text = clean(row['text'])
            if not quality.accepts(text):
                continue
            digest = _digest(text)
            if digest in seen:
                continue
            seen.add(digest)
            added.append(digest)
            line = text + '<|eod|>\n'
            handle.write(line)
            written += len(line.encode('utf-8'))
            if written >= byte_budget:
                break
    return stream.state_dict(), added.tobytes(), written


class ShardState:
    """Progress shared by all sessions: next shard number, stream positions, document hashes."""

    FILE_NAME = 'corpus_state.json'

    def __init__(self, directory):
        self.directory = directory
        self.next_shard = 0
        self.positions = {}

    @classmethod
    def restore(cls, directory, input_dir):
        """Continues from the most advanced state found among the outputs of earlier sessions."""
        candidates = [path for root in (directory, input_dir) if root.is_dir()
                      for path in root.rglob(cls.FILE_NAME)]
        state = cls(directory)
        if not candidates:
            return state
        latest = max(candidates, key=lambda path: json.loads(path.read_text(encoding='utf-8'))['next_shard'])
        stored = json.loads(latest.read_text(encoding='utf-8'))
        state.next_shard = stored['next_shard']
        state.positions = stored['positions']
        if latest.parent != directory:
            for hashes in latest.parent.glob('seen_*.bin'):
                shutil.copy2(hashes, directory / hashes.name)
        return state

    def seen_path(self, source):
        return self.directory / f'seen_{source.name}.bin'

    def commit(self, results):
        for source, (position, hashes, _) in results.items():
            with self.seen_path(source).open('ab') as handle:
                handle.write(hashes)
            self.positions[source.name] = position
        self.next_shard += 1
        temporary = self.directory / (self.FILE_NAME + '.tmp')
        temporary.write_text(json.dumps({'next_shard': self.next_shard, 'positions': self.positions}),
                             encoding='utf-8')
        os.replace(temporary, self.directory / self.FILE_NAME)


class ShardedCorpusBuilder:
    """Produces shards until the target, the time limit or the disk limit is reached."""

    def __init__(self, engine, tokenizer, directory, text_dir, input_dir, shard_tokens=1_000_000_000,
                 sources=LARGE_PRETRAIN, collector=collect):
        self._engine = engine
        self._tokenizer = tokenizer
        self._directory = directory
        self._text_dir = text_dir
        self._input_dir = input_dir
        self._shard_tokens = shard_tokens
        self._sources = sources
        self._collect = collector

    def build(self, total_shards, max_hours, max_output_bytes=18_000_000_000):
        self._directory.mkdir(parents=True, exist_ok=True)
        self._text_dir.mkdir(parents=True, exist_ok=True)
        state = ShardState.restore(self._directory, self._input_dir)
        print(f'[large] {state.next_shard} of {total_shards} shards are ready', flush=True)
        deadline = time.monotonic() + max_hours * 3600
        shard_bytes = self._shard_tokens * 2
        longest = 0.0
        while state.next_shard < total_shards:
            if time.monotonic() + longest * 1.25 >= deadline:
                print('[large] not enough time for another shard: save the output and run again')
                break
            if self._output_bytes() + shard_bytes > max_output_bytes:
                print('[large] output disk is almost full: save the output and run again')
                break
            started = time.monotonic()
            self._build_shard(state)
            longest = max(longest, time.monotonic() - started)
            print(f'[large] shard {state.next_shard}/{total_shards} done in '
                  f'{(time.monotonic() - started) / 60:.0f} min', flush=True)

    def _output_bytes(self):
        return sum(path.stat().st_size for path in self._directory.rglob('*') if path.is_file())

    def _build_shard(self, state):
        parts = {source: self._text_dir / f'{source.name}.txt' for source in self._sources}
        context = multiprocessing.get_context('spawn')
        with ProcessPoolExecutor(max_workers=os.cpu_count(), mp_context=context) as pool:
            futures = {
                source: pool.submit(
                    self._collect, source, state.positions.get(source.name),
                    int(source.weight * self._shard_tokens * source.bytes_per_token * _SURPLUS),
                    parts[source], state.seen_path(source))
                for source in self._sources}
            results = {source: future.result() for source, future in futures.items()}

        command = [str(self._engine), 'build-corpus', '--compact', '--tokens', str(self._shard_tokens),
                   '--tokenizer', str(self._tokenizer),
                   '--out', str(self._directory / f'shard_{state.next_shard:04d}.tok')]
        for source, (_, _, written) in results.items():
            if written:
                command += ['--source', f'{parts[source]}:{source.weight}:tagged']
            else:
                print(f'[large] {source.name} is exhausted')
        subprocess.run(command, check=True)
        state.commit(results)
        for part in parts.values():
            part.unlink(missing_ok=True)
