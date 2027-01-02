"""Offline tests of the data pipeline; with an ngrc binary present they also feed it the output."""
from pathlib import Path
import os
import random
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'kaggle' / 'gdn_v3_baseline'))

from data_pipeline.dialog import DialogNormalizer, render  # noqa: E402
from data_pipeline.producers import OasstDialogs, SaigaDialogs, WebDocuments  # noqa: E402
from data_pipeline.recipes import RECIPES  # noqa: E402
from data_pipeline.synthetic import IdentityDialogs, Identity, RecallDialogs, ToolDialogs  # noqa: E402
from data_pipeline.large import LargeSource, ShardState, ShardedCorpusBuilder  # noqa: E402
from data_pipeline.text import StrictDocumentFilter  # noqa: E402
from data_pipeline.text import clean  # noqa: E402
from data_pipeline.writer import CorpusWriter  # noqa: E402
from environment import Environment  # noqa: E402


class Rows:
    def __init__(self, rows, failures=0):
        self._rows = rows
        self._failures = failures

    def rows(self):
        for index, row in enumerate(self._rows):
            if index == 1 and self._failures:
                self._failures -= 1
                raise ConnectionError('dropped')
            yield row


def exchange(question, answer):
    return [{'role': 'user', 'content': question}, {'role': 'assistant', 'content': answer}]


def fake_collect(source, position, byte_budget, output, seen_path):
    """Stands in for the network in the shard builder test."""
    text = ''.join(f'A short story number {index} about a river.<|eod|>\n' for index in range(2000))
    output.write_text(text, encoding='utf-8')
    return {'row': 1}, b'', len(text)


class PipelineTests(unittest.TestCase):
    def test_control_markers_cannot_survive_cleaning(self):
        self.assertEqual(clean('a<|en<|end|>d|>b'), 'ab')

    def test_normalizer_keeps_good_and_rejects_broken_dialogs(self):
        normalizer = DialogNormalizer()
        self.assertEqual(render(normalizer.normalize(exchange('hi', 'hello'))),
                         '<|user|>hi<|end|><|assistant|>hello<|end|><|eod|>')
        self.assertIsNone(normalizer.normalize([{'role': 'user', 'content': 'hi'}]))
        self.assertIsNone(normalizer.normalize(exchange('who?', "I'm ChatGPT, made by OpenAI.")))
        self.assertIsNone(normalizer.normalize(exchange('кто ты?', 'Я — Сайга, ассистент.')))

    def test_saiga_filter(self):
        messages = [{'role': 'system', 'content': 'Ты — Сайга, русскоязычный ассистент.'},
                    {'role': 'user', 'content': 'привет'}, {'role': 'bot', 'content': 'здравствуйте'}]
        good = {'messages': messages, 'language': 'Russian', 'is_bad_by_regex': False, 'opus_score': 9}
        rows = [good, {**good, 'language': 'English'}, {**good, 'opus_score': 3}, {**good, 'is_bad_by_regex': True}]
        self.assertEqual(list(SaigaDialogs(Rows(rows)).records()),
                         ['<|user|>привет<|end|><|assistant|>здравствуйте<|end|><|eod|>'])

    def test_oasst_follows_best_ranked_branch(self):
        def node(identifier, parent, role, text, rank=None):
            return {'message_id': identifier, 'parent_id': parent, 'role': role, 'text': text, 'rank': rank,
                    'lang': 'en', 'deleted': False, 'review_result': True}
        rows = [node('1', None, 'prompter', 'q'), node('2', '1', 'assistant', 'worse', 1),
                node('3', '1', 'assistant', 'best', 0)]
        self.assertEqual(list(OasstDialogs(Rows(rows)).records()),
                         ['<|user|>q<|end|><|assistant|>best<|end|><|eod|>'])

    def test_writer_retries_without_duplicates(self):
        texts = [f'Document number {index} talks about rivers and towns at some length. ' * 8
                 for index in range(3)]
        producer = WebDocuments(Rows([{'text': text} for text in texts], failures=1), 'en')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'docs.txt'
            CorpusWriter(path, 10 ** 9, retry_delay=0).write(producer)
            self.assertEqual(path.read_text(encoding='utf-8').count('<|eod|>'), 3)

    def test_environment_selects_paths_and_newest_artifact(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            server = Environment.detect(root / 'absent', {'GYDRA_HOME': directory})
            self.assertEqual((server.work_dir, server.session_hours), (root / 'work', 0.0))
            (server.input_dir / 'nested').mkdir(parents=True)
            server.work_dir.mkdir()
            old, new = server.input_dir / 'nested' / 'model.ckpt', server.work_dir / 'model.ckpt'
            for stamp, path in enumerate((old, new), start=1):
                path.write_bytes(b'x')
                os.utime(path, (stamp, stamp))
            self.assertEqual(server.find_artifact('model.ckpt'), new)
            with self.assertRaises(FileNotFoundError):
                server.require_artifact('missing.bin')
            (root / 'working').mkdir()
            self.assertEqual(Environment.detect(root, {}).work_dir, root / 'working' / 'ngrc')

    def test_recall_answers_follow_the_stated_facts(self):
        checked = 0
        for record in RecallDialogs(300).records():
            turns = re.findall(r'<\|(user|assistant)\|>(.*?)<\|end\|>', record)
            stated = {sentence.rstrip('.') for role, text in turns if role == 'user'
                      for sentence in text.split('. ')}
            for role, text in turns:
                # Every answer about somebody must repeat one of the stated sentences.
                if role == 'assistant' and re.search(r' (в городе|есть|—|lives in|has a|drink is) ', text):
                    self.assertIn(text.rstrip('.'), stated)
                    checked += 1
        self.assertGreater(checked, 300)

    def test_strict_filter_rejects_repetition(self):
        quality = StrictDocumentFilter('en')
        self.assertFalse(quality.accepts('the same words again and again. ' * 30))
        rng = random.Random(1)
        varied = ' '.join(''.join(rng.choice('abcdefghij') for _ in range(5)) for _ in range(120)) + '.'
        self.assertTrue(quality.accepts(varied))

    def test_shard_state_continues_from_the_most_advanced_output(self):
        source = LargeSource('web', 1.0, 'repo', None, 'en', 4.0)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ('first', 'input', 'second'):
                (root / name).mkdir()
            state = ShardState(root / 'first')
            state.commit({source: ({'row': 7}, b'12345678', 10)})
            os.rename(root / 'first', root / 'input' / 'first')
            restored = ShardState.restore(root / 'second', root / 'input')
            self.assertEqual((restored.next_shard, restored.positions), (1, {'web': {'row': 7}}))
            self.assertEqual(restored.seen_path(source).read_bytes(), b'12345678')

    @unittest.skipUnless((ROOT / 'ngrc').is_file(), 'ngrc binary is not built')
    def test_compact_shard_is_built_and_read_by_the_engine(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            CorpusWriter(work / 'seed.txt', 10 ** 9).write(ToolDialogs(200))
            subprocess.run([str(ROOT / 'ngrc'), 'build-corpus', '--source', f'{work}/seed.txt:1:tagged',
                            '--tokens', '5000', '--bpe-size', '600', '--out', str(work / 'donor.tok')],
                           check=True, capture_output=True)
            source = LargeSource('web', 1.0, 'repo', None, 'en', 4.0)
            builder = ShardedCorpusBuilder(
                ROOT / 'ngrc', work / 'donor.tok', work / 'shards', work / 'text', work / 'input',
                shard_tokens=2000, sources=(source,), collector=fake_collect)
            builder.build(total_shards=2, max_hours=1)
            shard = work / 'shards' / 'shard_0001.tok'
            self.assertEqual(shard.read_bytes()[:4], b'TOK2')
            info = subprocess.run([str(ROOT / 'ngrc'), 'info', str(shard)], check=True,
                                  capture_output=True, text=True).stdout
            self.assertIn('TOK2', info)
            subprocess.run([str(ROOT / 'ngrc'), 'train', str(shard), '--device', 'cpu', '--d', '32',
                            '--layers', '1', '--heads', '4', '--d-ff', '64', '--seq-len', '16', '--batch', '2',
                            '--steps', '2', '--out', str(work / 'model.bin')], check=True, capture_output=True)

    def test_recipe_weights_are_shares(self):
        for sources in RECIPES.values():
            self.assertAlmostEqual(sum(source.weight for source in sources), 1.0)

    @unittest.skipUnless((ROOT / 'ngrc').is_file(), 'ngrc binary is not built')
    def test_engine_accepts_generated_dialogs(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            CorpusWriter(work / 'identity.txt', 10 ** 9, shuffle_buffer=16).write(IdentityDialogs(Identity(), 200))
            CorpusWriter(work / 'tools.txt', 10 ** 9).write(ToolDialogs(200))
            subprocess.run([str(ROOT / 'ngrc'), 'build-corpus', '--source', f'{work}/identity.txt:1:tagged',
                            '--source', f'{work}/tools.txt:1:tagged', '--tokens', '20000', '--bpe-size', '600',
                            '--out', str(work / 'sft.tok')], check=True, capture_output=True)
            log = subprocess.run(
                [str(ROOT / 'ngrc'), 'train', str(work / 'sft.tok'), '--sft-mask', '--device', 'cpu', '--d', '32',
                 '--layers', '1', '--heads', '4', '--d-ff', '64', '--seq-len', '16', '--batch', '2',
                 '--steps', '2', '--out', str(work / 'model.bin')],
                check=True, capture_output=True, text=True).stdout
            self.assertRegex(log, r'loss on [1-9]')


if __name__ == '__main__':
    unittest.main()
