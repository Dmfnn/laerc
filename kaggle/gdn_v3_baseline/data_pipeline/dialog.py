"""Dialogue model and its serialisation into the engine's tagged format."""
from dataclasses import dataclass
import re

from .text import clean

SYSTEM, USER, ASSISTANT = 'system', 'user', 'assistant'

_FOREIGN_NAMES = (r"\b(ChatGPT|GPT-?\d|OpenAI|Claude|Anthropic|SmolLM|Llama|Gemini|Saiga|Сайга|YandexGPT|"
                  r"GigaChat|ГигаЧат|Mistral|Qwen|Hugging ?Face)")

# Replies in which another assistant introduces itself would contradict the model's own identity.
_FOREIGN_IDENTITY = re.compile(
    r"(\bI\s+am|\bI'm|\bmy name is|\bЯ\s*[—–-]?|меня зовут)[^.!?\n]{0,60}" + _FOREIGN_NAMES,
    re.IGNORECASE)

# A system prompt that assigns such a name is dropped; the exchange itself stays usable.
_FOREIGN_PERSONA = re.compile(r"(\bYou\s+are|\bТы)\b[^.!?\n]{0,60}" + _FOREIGN_NAMES, re.IGNORECASE)


@dataclass(frozen=True)
class Turn:
    role: str
    content: str


@dataclass(frozen=True)
class ToolCall:
    name: str
    argument: str
    result: str


@dataclass(frozen=True)
class ToolTurn:
    """Assistant turn that calls a tool and answers from its result."""
    call: ToolCall
    answer: str
    preamble: str = ''


def render(turns):
    """Serialises turns into one tagged dialogue terminated by <|eod|>."""
    parts = []
    for turn in turns:
        if isinstance(turn, ToolTurn):
            parts.append(
                f'<|assistant|>{turn.preamble}<|call|>{turn.call.name}\n{turn.call.argument}<|/call|>'
                f'<|result|>{turn.call.result}<|/result|>{turn.answer}<|end|>')
        else:
            parts.append(f'<|{turn.role}|>{turn.content}<|end|>')
    return ''.join(parts) + '<|eod|>'


class DialogNormalizer:
    """Turns raw role/content messages into a clean dialogue, or rejects them."""

    _ROLES = {'system': SYSTEM, 'user': USER, 'prompter': USER,
              'assistant': ASSISTANT, 'bot': ASSISTANT}

    def __init__(self, max_chars=6000, max_turns=12):
        self._max_chars = max_chars
        self._max_turns = max_turns

    def normalize(self, messages):
        turns = []
        for message in messages:
            role = self._ROLES.get(message.get('role'))
            content = clean(message.get('content') or '')
            if role is None or not content or '```' in content:  # code is not a goal of the model
                return None
            if role == ASSISTANT and _FOREIGN_IDENTITY.search(content):
                return None
            if role == SYSTEM and _FOREIGN_PERSONA.search(content):
                continue
            turns.append(Turn(role, content))

        body = turns[1:] if turns and turns[0].role == SYSTEM else turns
        alternates = all(turn.role == (USER if index % 2 == 0 else ASSISTANT)
                         for index, turn in enumerate(body))
        if not body or not alternates:
            return None

        # Long dialogues are cut at a finished exchange instead of being dropped.
        kept, size = [], 0
        for turn in turns:
            size += len(turn.content)
            if size > self._max_chars or len(kept) >= self._max_turns:
                break
            kept.append(turn)
        while kept and kept[-1].role != ASSISTANT:
            kept.pop()
        return kept or None
