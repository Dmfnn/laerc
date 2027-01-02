"""Training pipeline: download the data, build the corpora once, train in resumable runs.

    python3 run.py corpus     # CPU is enough: download datasets and build both corpora
    python3 run.py pretrain   # GPU, repeat until all steps are done
    python3 run.py sft        # GPU, after pretraining
    python3 run.py corpus-large --shards 10   # CPU: 1B token shards, repeat until all are built

On Kaggle attach the outputs of earlier sessions as inputs. On any other machine put them
under $GYDRA_HOME/input (default ~/gydra/input); results are written to $GYDRA_HOME/work.
"""
from dataclasses import dataclass
from pathlib import Path
import argparse
import shutil
import subprocess

from data_pipeline.large import ShardedCorpusBuilder
from data_pipeline.prepare import prepare, verify
from environment import Environment

SOURCE_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Phase:
    name: str
    recipe: str
    tokens: int
    train_args: tuple
    tokenizer_from: str = ''  # phase whose tokenizer is reused
    init_from: str = ''       # phase whose final weights start this one


MODEL_ARGS = ('--d', '768', '--heads', '12', '--layers', '12', '--d-ff', '2048', '--conv-k', '4')

PHASES = {
    'pretrain': Phase(
        name='gydra_pretrain',
        recipe='pretrain',
        tokens=1_600_000_000,
        train_args=MODEL_ARGS + (
            '--steps', '65000', '--batch', '32', '--seq-len', '384', '--grad-accum', '2',
            '--lr', '6e-4', '--min-lr', '6e-5', '--warmup', '1500', '--wd', '0.05', '--clip', '1.0',
            '--val-every', '1000', '--save-every', '1000', '--log-every', '100'),
    ),
    'sft': Phase(
        name='gydra_sft_v2',  # new recipe: must not pick up files of the first one
        recipe='sft',
        tokens=40_000_000,
        train_args=(
            '--sft-mask', '--steps', '5000', '--batch', '32', '--seq-len', '384', '--grad-accum', '2',
            '--lr', '5e-5', '--min-lr', '5e-6', '--warmup', '200', '--wd', '0.01', '--clip', '1.0',
            '--val-every', '250', '--save-every', '500', '--log-every', '50'),
        tokenizer_from='gydra_pretrain',
        init_from='gydra_pretrain',
    ),
}


class Pipeline:
    """Runs the stages inside one environment."""

    def __init__(self, environment):
        self._env = environment

    def build_corpora(self):
        self._build_engine(use_cuda=False)
        for phase in PHASES.values():
            if self._env.find_artifact(f'{phase.name}.tok') is None:
                verify(phase.recipe)
        for phase in PHASES.values():
            self._prepare_corpus(phase)

    def build_large_corpus(self, shards, hours):
        """Shards reuse the tokenizer of the first model, so its weights can be trained further."""
        donor = (self._env.find_artifact('gydra_pretrain.tok')
                 or self._env.require_artifact('gydra_pretrain.bin'))
        self._build_engine(use_cuda=False)
        ShardedCorpusBuilder(
            self._env.work_dir / 'ngrc', donor, self._env.work_dir / 'large',
            self._env.text_dir, self._env.input_dir).build(shards, hours)

    def train(self, phase):
        self._build_engine(use_cuda=True)
        corpus = self._prepare_corpus(phase)
        model = f'{phase.name}.bin'
        args = ['./ngrc', 'train', corpus, '--out', model,
                '--max-hours', str(self._env.session_hours), *phase.train_args]
        checkpoint = self._env.find_artifact(f'{model}.ckpt')
        if checkpoint is not None:
            args += ['--resume', str(checkpoint)]
        elif phase.init_from:
            args += ['--init', str(self._env.require_artifact(f'{phase.init_from}.bin'))]
        self._run(*args)
        self._run('./ngrc', 'quantize', model, '--q4', '--out', f'{phase.name}_q4.bin')

    def _run(self, *args):
        print('[pipeline] running', ' '.join(args), flush=True)
        subprocess.run(args, cwd=self._env.work_dir, check=True)

    def _build_engine(self, use_cuda):
        work_dir = self._env.work_dir
        work_dir.mkdir(parents=True, exist_ok=True)
        for name in ('src', 'archive'):
            shutil.copytree(SOURCE_DIR / name, work_dir / name, dirs_exist_ok=True)
        shutil.copy2(SOURCE_DIR / 'Makefile', work_dir / 'Makefile')
        # Objects of another machine or CUDA version must not be reused.
        self._run('make', 'clean')
        self._run('make', f'USE_CUDA={int(use_cuda)}')

    def _prepare_corpus(self, phase):
        """Resuming relies on an unchanged corpus, so an existing one is always reused."""
        existing = self._env.find_artifact(f'{phase.name}.tok')
        if existing is not None:
            return str(existing)

        args = ['./ngrc', 'build-corpus', '--tokens', str(phase.tokens), '--out', f'{phase.name}.tok']
        for path, weight in prepare(phase.recipe, self._env.text_dir):
            args += ['--source', f'{path}:{weight}:tagged']
        if phase.tokenizer_from:
            donor = (self._env.find_artifact(f'{phase.tokenizer_from}.tok')
                     or self._env.require_artifact(f'{phase.tokenizer_from}.bin'))
            args += ['--tokenizer', str(donor)]
        else:
            args += ['--bpe-size', '16384', '--bpe-bytes', str(32 * 1024 * 1024)]
        self._run(*args)
        shutil.rmtree(self._env.text_dir)
        return f'{phase.name}.tok'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('stage', choices=('corpus', 'corpus-large', *PHASES))
    parser.add_argument('--shards', type=int, default=10, help='corpus-large: total billions of tokens')
    parser.add_argument('--hours', type=float, default=11.0, help='corpus-large: time limit of this run')
    arguments = parser.parse_args()
    stage = arguments.stage

    pipeline = Pipeline(Environment.detect())
    if stage == 'corpus-large':
        pipeline.build_large_corpus(arguments.shards, arguments.hours)
    elif stage == 'corpus':
        pipeline.build_corpora()
    else:
        pipeline.train(PHASES[stage])


if __name__ == '__main__':
    main()
