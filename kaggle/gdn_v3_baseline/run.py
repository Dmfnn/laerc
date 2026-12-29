"""Kaggle pipeline: download the data, build the corpora once, train in resumable sessions.

    python3 run.py corpus     # CPU session: download datasets and build both corpora
    python3 run.py pretrain   # GPU sessions, repeat until all steps are done
    python3 run.py sft        # GPU session(s) after pretraining

Attach the outputs of earlier sessions as input datasets: corpora and checkpoints are found there.
"""
from dataclasses import dataclass
from pathlib import Path
import argparse
import shutil
import subprocess

from data_pipeline.prepare import prepare, verify

SOURCE_DIR = Path(__file__).resolve().parent
WORK_DIR = Path('/kaggle/working/ngrc')
TEXT_DIR = Path('/kaggle/temp/ngrc-text')  # raw text is large and not worth keeping in the output
INPUT_DIR = Path('/kaggle/input')

SESSION_HOURS = 10.5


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
        name='gydra_sft',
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


def run(*args):
    print('[kaggle] running', ' '.join(args), flush=True)
    subprocess.run(args, cwd=WORK_DIR, check=True)


def find_artifact(name):
    """Returns the newest file of that name from this session or an attached dataset."""
    matches = [path for path in (WORK_DIR / name,) if path.is_file()]
    matches += [path for path in INPUT_DIR.rglob(name) if path.is_file()]
    return max(matches, key=lambda path: path.stat().st_mtime, default=None)


def prepare_workspace(use_cuda):
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    for name in ('src', 'archive'):
        shutil.copytree(SOURCE_DIR / name, WORK_DIR / name, dirs_exist_ok=True)
    shutil.copy2(SOURCE_DIR / 'Makefile', WORK_DIR / 'Makefile')
    run('make', f'USE_CUDA={int(use_cuda)}')


def require(name):
    path = find_artifact(name)
    if path is None:
        raise FileNotFoundError(f'{name} not found: attach the output of the session that produced it')
    return str(path)


def prepare_corpus(phase):
    """Resuming relies on an unchanged corpus, so an existing one is always reused."""
    existing = find_artifact(f'{phase.name}.tok')
    if existing is not None:
        return str(existing)

    args = ['./ngrc', 'build-corpus', '--tokens', str(phase.tokens), '--out', f'{phase.name}.tok']
    for path, weight in prepare(phase.recipe, TEXT_DIR):
        args += ['--source', f'{path}:{weight}:tagged']
    if phase.tokenizer_from:
        donor = find_artifact(f'{phase.tokenizer_from}.tok') or require(f'{phase.tokenizer_from}.bin')
        args += ['--tokenizer', str(donor)]
    else:
        args += ['--bpe-size', '16384', '--bpe-bytes', str(32 * 1024 * 1024)]
    run(*args)
    shutil.rmtree(TEXT_DIR)
    return f'{phase.name}.tok'


def train(phase, corpus):
    model = f'{phase.name}.bin'
    args = ['./ngrc', 'train', corpus, '--out', model, '--max-hours', str(SESSION_HOURS), *phase.train_args]
    checkpoint = find_artifact(f'{model}.ckpt')
    if checkpoint is not None:
        args += ['--resume', str(checkpoint)]
    elif phase.init_from:
        args += ['--init', require(f'{phase.init_from}.bin')]
    run(*args)
    run('./ngrc', 'quantize', model, '--q4', '--out', f'{phase.name}_q4.bin')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('stage', choices=('corpus', *PHASES))
    stage = parser.parse_args().stage

    if stage == 'corpus':
        prepare_workspace(use_cuda=False)
        for phase in PHASES.values():
            if find_artifact(f'{phase.name}.tok') is None:
                verify(phase.recipe)
        for phase in PHASES.values():
            prepare_corpus(phase)
        return
    prepare_workspace(use_cuda=True)
    phase = PHASES[stage]
    train(phase, prepare_corpus(phase))


if __name__ == '__main__':
    main()
