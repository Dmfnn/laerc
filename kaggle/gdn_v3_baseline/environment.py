"""Where the pipeline keeps its files: a Kaggle session or any other Linux GPU machine."""
from dataclasses import dataclass
from pathlib import Path
import os

KAGGLE_ROOT = Path('/kaggle')
KAGGLE_SESSION_HOURS = 10.5  # leaves time to save and quantize before the 12 h limit


@dataclass(frozen=True)
class Environment:
    work_dir: Path        # builds, corpora, checkpoints and models
    text_dir: Path        # downloaded raw text, deleted once a corpus is built
    input_dir: Path       # artifacts brought from earlier sessions, searched recursively
    session_hours: float  # training time limit of one run, 0 means unlimited

    @classmethod
    def detect(cls, kaggle_root=KAGGLE_ROOT, variables=None):
        """A rented server keeps everything under GYDRA_HOME (default: ~/gydra)."""
        variables = os.environ if variables is None else variables
        if (kaggle_root / 'working').is_dir():
            return cls(kaggle_root / 'working' / 'ngrc', kaggle_root / 'temp' / 'ngrc-text',
                       kaggle_root / 'input', KAGGLE_SESSION_HOURS)
        home = Path(variables.get('GYDRA_HOME') or Path.home() / 'gydra')
        return cls(home / 'work', home / 'text', home / 'input', 0.0)

    def find_artifact(self, name):
        """Returns the newest file of that name from earlier runs or the input directory."""
        matches = [path for path in (self.work_dir / name,) if path.is_file()]
        matches += [path for path in self.input_dir.rglob(name) if path.is_file()]
        return max(matches, key=lambda path: path.stat().st_mtime, default=None)

    def require_artifact(self, name):
        path = self.find_artifact(name)
        if path is None:
            raise FileNotFoundError(
                f'{name} not found in {self.work_dir} or {self.input_dir}: '
                'bring the output of the run that produced it')
        return path
