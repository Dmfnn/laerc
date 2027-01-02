"""Access to Hugging Face datasets."""


class HubDataset:
    """A dataset split, streamed so that only the needed part is downloaded."""

    def __init__(self, repo, config=None, split='train'):
        self.repo = repo
        self.config = config
        self.split = split

    def stream(self):
        """Iterable dataset whose position can be saved with state_dict and restored later."""
        from datasets import load_dataset  # imported lazily: not needed for synthetic data
        return load_dataset(self.repo, self.config, split=self.split, streaming=True)

    def rows(self):
        return iter(self.stream())

    def __str__(self):
        return f'{self.repo}[{self.config or "default"}]'
