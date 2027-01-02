"""Single description of every data source: where it comes from and its share of a corpus."""
from dataclasses import dataclass
from typing import Callable

from .hub import HubDataset
from .producers import MessageDialogs, OasstDialogs, Producer, SaigaDialogs, WebDocuments
from .synthetic import Identity, IdentityDialogs, RecallDialogs, ToolDialogs

MB = 1_000_000


@dataclass(frozen=True)
class Source:
    name: str
    weight: float        # share of the tokens of its phase
    byte_budget: int     # how much text to download
    producer: Callable[[], Producer]
    shuffle_buffer: int = 0

    @property
    def file_name(self):
        return f'{self.name}.txt'


def _smoltalk(config):
    return lambda: MessageDialogs(HubDataset('HuggingFaceTB/smoltalk', config))


IDENTITY = Identity()

PRETRAIN = (
    Source('ru_wikipedia', 0.20, 1200 * MB,
           lambda: WebDocuments(HubDataset('wikimedia/wikipedia', '20231101.ru'), 'ru')),
    Source('ru_web', 0.30, 1800 * MB,
           lambda: WebDocuments(HubDataset('HuggingFaceFW/fineweb-2', 'rus_Cyrl'), 'ru')),
    Source('en_educational', 0.32, 2100 * MB,
           lambda: WebDocuments(HubDataset('HuggingFaceFW/fineweb-edu'), 'en')),
    Source('en_wikipedia', 0.10, 700 * MB,
           lambda: WebDocuments(HubDataset('wikimedia/wikipedia', '20231101.en'), 'en')),
    Source('en_stories', 0.08, 500 * MB,
           lambda: WebDocuments(HubDataset('roneneldan/TinyStories'), 'en', min_chars=100)),
)

SFT = (
    Source('ru_dialogs', 0.42, 80 * MB,
           lambda: SaigaDialogs(HubDataset('IlyaGusev/saiga_scored')), shuffle_buffer=50_000),
    Source('assistant_trees', 0.06, 18 * MB,
           lambda: OasstDialogs(HubDataset('OpenAssistant/oasst2')), shuffle_buffer=10_000),
    Source('en_everyday', 0.10, 7 * MB, _smoltalk('everyday-conversations'), shuffle_buffer=3_000),
    Source('en_general', 0.15, 30 * MB, _smoltalk('smol-magpie-ultra'), shuffle_buffer=20_000),
    Source('en_rewrite', 0.05, 12 * MB, _smoltalk('smol-rewrite'), shuffle_buffer=5_000),
    Source('en_summarize', 0.05, 12 * MB, _smoltalk('smol-summarize'), shuffle_buffer=5_000),
    # Small on purpose: there are only about 3000 distinct identity dialogues.
    Source('identity', 0.01, 2 * MB, lambda: IdentityDialogs(IDENTITY, count=30_000)),
    Source('recall', 0.10, 16 * MB, lambda: RecallDialogs(count=80_000)),
    Source('tools', 0.06, 10 * MB, lambda: ToolDialogs(count=60_000)),
)

RECIPES = {'pretrain': PRETRAIN, 'sft': SFT}
