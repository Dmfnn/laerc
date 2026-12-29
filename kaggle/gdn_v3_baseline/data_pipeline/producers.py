"""Producers yield ready corpus records (one document or one tagged dialogue each)."""
from abc import ABC, abstractmethod
from collections import defaultdict

from .dialog import DialogNormalizer, render
from .text import DocumentFilter, clean


class Producer(ABC):
    @abstractmethod
    def records(self):
        """Yields finished records without separators for plain documents."""


class WebDocuments(Producer):
    """Plain text documents of one language for pretraining."""

    def __init__(self, dataset, language, field='text', min_chars=300, max_chars=20_000):
        self._dataset = dataset
        self._field = field
        self._filter = DocumentFilter(language, min_chars, max_chars)

    def records(self):
        for row in self._dataset.rows():
            text = clean(row[self._field])
            if self._filter.accepts(text):
                yield text + '<|eod|>'


class MessageDialogs(Producer):
    """Datasets that store a list of {role, content} messages per row."""

    def __init__(self, dataset, normalizer=None):
        self._dataset = dataset
        self._normalizer = normalizer or DialogNormalizer()

    def accepts(self, row):
        return True

    def records(self):
        for row in self._dataset.rows():
            if not self.accepts(row):
                continue
            turns = self._normalizer.normalize(row['messages'])
            if turns:
                yield render(turns)


class SaigaDialogs(MessageDialogs):
    """IlyaGusev/saiga_scored restricted to well rated Russian dialogues."""

    _RUSSIAN = frozenset({'Russian', 'ru'})

    def __init__(self, dataset, min_score=8, normalizer=None):
        super().__init__(dataset, normalizer)
        self._min_score = min_score

    def accepts(self, row):
        return (row.get('language') in self._RUSSIAN and not row.get('is_bad_by_regex')
                and (row.get('opus_score') or 0) >= self._min_score)


class OasstDialogs(Producer):
    """OpenAssistant message trees: the best ranked branch of every accepted tree."""

    def __init__(self, dataset, languages=('ru', 'en'), normalizer=None):
        self._dataset = dataset
        self._languages = frozenset(languages)
        self._normalizer = normalizer or DialogNormalizer()

    def records(self):
        roots, children = [], defaultdict(list)
        for row in self._dataset.rows():
            if row.get('deleted') or row.get('review_result') is False or row.get('lang') not in self._languages:
                continue
            if row.get('parent_id'):
                children[row['parent_id']].append(row)
            else:
                roots.append(row)

        for root in roots:
            messages, node = [], root
            while node is not None:
                messages.append({'role': node['role'], 'content': node['text']})
                replies = children.get(node['message_id'])
                node = min(replies, key=self._rank) if replies else None
            turns = self._normalizer.normalize(messages)
            if turns:
                yield render(turns)

    @staticmethod
    def _rank(message):
        rank = message.get('rank')
        return rank if rank is not None else float('inf')
