"""Cleaning and quality rules shared by all converters."""
from collections import Counter
import re
import unicodedata

_CONTROL_MARKER = re.compile(r'<\|[^|<>]{0,32}\|>')
_EXTRA_BLANK_LINES = re.compile(r'\n{3,}')
_INVISIBLE = re.compile(r'[\x00-\x08\x0b-\x1f\x7f\u200b\ufeff]')


def clean(text):
    """Normalises line breaks and removes anything that could be read as a control token."""
    text = unicodedata.normalize('NFC', text.replace('\r\n', '\n').replace('\r', '\n'))
    text = _INVISIBLE.sub('', text)
    previous = None
    while previous != text:  # a removal may splice a new marker together
        previous = text
        text = _CONTROL_MARKER.sub('', text)
    return _EXTRA_BLANK_LINES.sub('\n\n', text).strip()


_CYRILLIC = re.compile(r'[\u0400-\u04ff]')
_LATIN = re.compile(r'[A-Za-z]')
_LETTER = re.compile(r'[^\W\d_]')
_WORD = re.compile(r'\w+')
_BOILERPLATE = re.compile(
    r'(cookies?\b.{0,40}\b(policy|consent)|all rights reserved|add to (cart|basket)|subscribe to our|'
    r'все права защищены|добавить в корзину|политик[аеуи] конфиденциальности|оставить комментарий)',
    re.IGNORECASE)


def cyrillic_share(text):
    cyrillic = len(_CYRILLIC.findall(text))
    latin = len(_LATIN.findall(text))
    return cyrillic / max(1, cyrillic + latin)


class DocumentFilter:
    """Rejects web documents that would teach noise: fragments, menus, spam, wrong language."""

    def __init__(self, language, min_chars=300, max_chars=20_000):
        self._language = language
        self._min_chars = min_chars
        self._max_chars = max_chars

    def accepts(self, text):
        if not self._min_chars <= len(text) <= self._max_chars:
            return False
        share = cyrillic_share(text)
        if (self._language == 'ru' and share < 0.7) or (self._language == 'en' and share > 0.1):
            return False
        letters = len(_LETTER.findall(text))
        if letters / len(text) < 0.6:
            return False
        lines = [line for line in text.split('\n') if line.strip()]
        if len(lines) >= 8:
            if sum(len(line) for line in lines) / len(lines) < 40:
                return False  # navigation menus and link lists
            if Counter(lines).most_common(1)[0][1] > max(3, len(lines) // 5):
                return False
        return True


class StrictDocumentFilter(DocumentFilter):
    """Additionally rejects shop and site boilerplate and text that keeps repeating itself."""

    def accepts(self, text):
        if not super().accepts(text) or len(_BOILERPLATE.findall(text)) >= 2:
            return False
        words = _WORD.findall(text.lower())
        if len(words) < 40:
            return False
        trigrams = list(zip(words, words[1:], words[2:]))
        return len(set(trigrams)) / len(trigrams) >= 0.85
