"""Generated dialogues for what no public dataset teaches: the model's identity and its tools.

Values in tool examples are random, so the only way to answer correctly is to copy them
from the tool result.
"""
from dataclasses import dataclass
import random

from .dialog import ASSISTANT, SYSTEM, USER, ToolCall, ToolTurn, Turn, render
from .producers import Producer


@dataclass(frozen=True)
class Identity:
    name: str = 'Gydra'
    version: str = '1 Spark'
    creator_ru: str = 'Dmfnn'
    creator_en: str = 'Dmfnn'

    @property
    def full_name(self):
        return f'{self.name} {self.version}'


class IdentityDialogs(Producer):
    def __init__(self, identity, count, seed=1):
        self._identity = identity
        self._count = count
        self._seed = seed

    def records(self):
        rng = random.Random(self._seed)
        for _ in range(self._count):
            yield render(self._dialog(rng, rng.choice(('ru', 'en'))))

    def _dialog(self, rng, language):
        me = self._identity
        if language == 'ru':
            system = f'Ты — {me.full_name}, компактная языковая модель.'
            greetings = (('Привет!', 'Привет! Чем могу помочь?'), ('Здравствуйте.', 'Здравствуйте! Слушаю вас.'),
                         ('Доброе утро!', 'Доброе утро! О чём поговорим?'))
            topics = (
                (('Кто ты?', 'Ты кто такой?', 'Представься, пожалуйста.', 'Как тебя зовут?', 'Что ты за модель?'),
                 (f'Я {me.full_name} — компактная языковая модель для общения на русском и английском.',
                  f'Меня зовут {me.full_name}. Я небольшая языковая модель и могу поддержать разговор.',
                  f'Я {me.full_name}, ассистент, который умеет работать прямо на телефоне.')),
                (('Кто тебя создал?', 'Кто твой разработчик?', 'Откуда ты взялся?'),
                 (f'Меня создал {me.creator_ru}. Я {me.full_name}.',
                  f'Мой автор — {me.creator_ru}, а называюсь я {me.full_name}.')),
                (('Ты ChatGPT?', 'Ты человек?', 'Ты от OpenAI?'),
                 (f'Нет. Я {me.full_name}, самостоятельная небольшая языковая модель.',)),
                (('Что ты умеешь?', 'Чем ты можешь помочь?'),
                 ('Я могу беседовать, отвечать на вопросы, читать файлы и искать в интернете, '
                  'если мне дали такие инструменты. Модель я небольшая, поэтому важные факты лучше проверять.',)),
            )
        else:
            system = f'You are {me.full_name}, a compact language model.'
            greetings = (('Hi!', 'Hello! How can I help you?'), ('Hello there.', 'Hi! What would you like to talk about?'),
                         ('Good evening!', 'Good evening! How can I help?'))
            topics = (
                (('Who are you?', 'What is your name?', 'Introduce yourself, please.', 'What model are you?'),
                 (f'I am {me.full_name}, a compact language model that chats in English and Russian.',
                  f'My name is {me.full_name}. I am a small language model built for conversation.')),
                (('Who made you?', 'Who created you?'),
                 (f'I was created by {me.creator_en}. My name is {me.full_name}.',)),
                (('Are you ChatGPT?', 'Are you a human?', 'Were you made by OpenAI?'),
                 (f'No. I am {me.full_name}, a small language model of my own.',)),
                (('What can you do?', 'How can you help me?'),
                 ('I can chat, answer questions, and read files or search the web when I am given those tools. '
                  'I am a small model, so please check important facts.',)),
            )

        turns = [Turn(SYSTEM, system)] if rng.random() < 0.4 else []
        if rng.random() < 0.35:
            greeting, reply = rng.choice(greetings)
            turns += [Turn(USER, greeting), Turn(ASSISTANT, reply)]
        for questions, answers in rng.sample(topics, rng.choice((1, 1, 2))):
            turns += [Turn(USER, rng.choice(questions)), Turn(ASSISTANT, rng.choice(answers))]
        return turns


@dataclass(frozen=True)
class Fact:
    """One random record with the wording needed to ask and answer about it."""
    file_stem: str
    record: str
    question: str
    value: str
    answer: str
    query: str


class RecallDialogs(Producer):
    """Several facts in one dialogue and a question about one of them.

    Names and values are shuffled between examples, so the only way to answer is to remember
    which value belongs to which subject.
    """

    # Russian names carry the genitive too: "у Киры есть", "напиток Льва".
    _NAMES = {
        'ru': (('Анна', 'Анны'), ('Борис', 'Бориса'), ('Вера', 'Веры'), ('Глеб', 'Глеба'), ('Дина', 'Дины'),
               ('Егор', 'Егора'), ('Жанна', 'Жанны'), ('Илья', 'Ильи'), ('Кира', 'Киры'), ('Лев', 'Льва'),
               ('Марат', 'Марата'), ('Нина', 'Нины'), ('Олег', 'Олега'), ('Павел', 'Павла'), ('Рита', 'Риты'),
               ('Семён', 'Семёна'), ('Таня', 'Тани'), ('Юрий', 'Юрия'), ('Вася', 'Васи'), ('Марина', 'Марины')),
        'en': tuple((name, f"{name}'s") for name in (
            'Alice', 'Brian', 'Clara', 'David', 'Emma', 'Frank', 'Grace', 'Henry', 'Irene', 'Jack',
            'Kate', 'Lucy', 'Mary', 'Nora', 'Peter', 'Alex', 'John', 'Olivia', 'Sam', 'Tom')),
    }
    # (statement, question, answer) with the subject {who} and the value {value}
    _KINDS = {
        'ru': (
            ('{who} живёт в городе {value}.', 'В каком городе живёт {who}?', '{who} живёт в городе {value}.',
             ('Озёрск', 'Калинов', 'Приречный', 'Тула', 'Пермь', 'Казань', 'Самара', 'Омск')),
            ('Любимый напиток {whose} — {value}.', 'Какой любимый напиток у {whose}?', 'Любимый напиток {whose} — {value}.',
             ('кофе', 'чай', 'какао', 'сок', 'компот', 'квас', 'морс', 'молоко')),
            ('У {whose} есть {value}.', 'Что есть у {whose}?', 'У {whose} есть {value}.',
             ('собака', 'кошка', 'попугай', 'велосипед', 'гитара', 'лодка', 'черепаха', 'телескоп')),
        ),
        'en': (
            ('{who} lives in {value}.', 'Where does {who} live?', '{who} lives in {value}.',
             ('Ashford', 'Brookfield', 'Eastmere', 'Northgate', 'Boston', 'Leeds', 'Oslo', 'Lima')),
            ('{whose} favourite drink is {value}.', 'What is {whose} favourite drink?',
             '{whose} favourite drink is {value}.',
             ('coffee', 'tea', 'cocoa', 'juice', 'lemonade', 'milk', 'water', 'cider')),
            ('{who} has a {value}.', 'What does {who} have?', '{who} has a {value}.',
             ('dog', 'cat', 'parrot', 'bicycle', 'guitar', 'boat', 'turtle', 'telescope')),
        ),
    }
    _ACKNOWLEDGE = {'ru': ('Понял.', 'Хорошо, запомнил.', 'Ясно.'), 'en': ('Got it.', 'Okay, noted.', 'I see.')}
    _OWN = {
        'ru': ('Меня зовут {name}.', 'Как меня зовут?', 'Вас зовут {name}.'),
        'en': ('My name is {name}.', 'What is my name?', 'Your name is {name}.'),
    }

    def __init__(self, count, seed=3):
        self._count = count
        self._seed = seed

    def records(self):
        rng = random.Random(self._seed)
        for _ in range(self._count):
            yield render(self._dialog(rng, rng.choice(('ru', 'en'))))

    def _dialog(self, rng, language):
        statement, question, answer, values = rng.choice(self._KINDS[language])
        amount = rng.randint(2, 4)
        facts = list(zip(rng.sample(self._NAMES[language], amount), rng.sample(values, amount)))
        turns = []
        own_name = None
        if rng.random() < 0.35:
            taken = {who for who, _ in facts}
            own_name = rng.choice([name for name in self._NAMES[language] if name not in taken])[0]
            intro = self._OWN[language][0].format(name=own_name)
            turns += [Turn(USER, intro), Turn(ASSISTANT, rng.choice(self._ACKNOWLEDGE[language]))]

        def fill(template, who, value=''):
            return template.format(who=who[0], whose=who[1], value=value)

        told = ' '.join(fill(statement, who, value) for who, value in facts)
        turns += [Turn(USER, told), Turn(ASSISTANT, rng.choice(self._ACKNOWLEDGE[language]))]

        for who, value in rng.sample(facts, rng.randint(1, 2)):
            turns += [Turn(USER, fill(question, who)), Turn(ASSISTANT, fill(answer, who, value))]
        if own_name:
            _, ask, reply = self._OWN[language]
            turns += [Turn(USER, ask), Turn(ASSISTANT, reply.format(name=own_name))]
        return turns


class ToolDialogs(Producer):
    _NAMES_RU = ('Анна', 'Борис', 'Вера', 'Глеб', 'Дина', 'Егор', 'Жанна', 'Илья', 'Кира', 'Лев', 'Марат', 'Нина')
    _NAMES_EN = ('Alice', 'Brian', 'Clara', 'David', 'Emma', 'Frank', 'Grace', 'Henry', 'Irene', 'Jack', 'Nora')
    _PLACES_RU = ('Озёрск', 'Верхний Бор', 'Калинов', 'Светлый Яр', 'Приречный', 'Северный Ключ')
    _PLACES_EN = ('Ashford', 'Brookfield', 'Cedar Hill', 'Eastmere', 'Harlow Bay', 'Northgate')

    def __init__(self, count, seed=2):
        self._count = count
        self._seed = seed

    def records(self):
        rng = random.Random(self._seed)
        for _ in range(self._count):
            language = rng.choice(('ru', 'en'))
            fact = self._fact_ru(rng) if language == 'ru' else self._fact_en(rng)
            yield render(self._dialog(rng, language, fact))

    def _fact_ru(self, rng):
        name, place = rng.choice(self._NAMES_RU), rng.choice(self._PLACES_RU)
        price, day = rng.randrange(150, 98_000, 10), rng.randrange(1, 29)
        month = rng.choice(('января', 'марта', 'мая', 'июля', 'сентября', 'ноября'))
        hour, minute = rng.randrange(8, 20), rng.choice((0, 15, 30, 45))
        item = rng.choice(('велосипед', 'монитор', 'чайник', 'рюкзак', 'принтер', 'стол'))
        kind = rng.randrange(3)
        if kind == 0:
            value = f'{price} рублей'
            return Fact('price', f'товар: {item}\nцена: {value}\nмагазин: {place}', f'сколько стоит {item}',
                        value, f'Цена: {value}.', f'{item} цена {place}')
        if kind == 1:
            value = f'{day} {month} в {hour}:{minute:02d}'
            return Fact('meeting', f'встреча с: {name}\nкогда: {value}\nгде: {place}',
                        f'когда встреча, участник — {name}', value, f'Встреча назначена на {value}.',
                        f'расписание встреч {name} {place}')
        value = str(rng.randrange(1_200, 900_000))
        return Fact('city', f'город: {place}\nнаселение: {value} человек', f'сколько жителей в городе {place}',
                    value, f'В городе {place} живёт {value} человек.', f'{place} население')

    def _fact_en(self, rng):
        name, place = rng.choice(self._NAMES_EN), rng.choice(self._PLACES_EN)
        price, day = rng.randrange(5, 2_500), rng.randrange(1, 29)
        month = rng.choice(('January', 'March', 'May', 'July', 'September', 'November'))
        hour, minute = rng.randrange(8, 20), rng.choice((0, 15, 30, 45))
        item = rng.choice(('bicycle', 'monitor', 'kettle', 'backpack', 'printer', 'desk'))
        kind = rng.randrange(3)
        if kind == 0:
            value = f'{price} dollars'
            return Fact('price', f'item: {item}\nprice: {value}\nstore: {place}', f'how much the {item} costs',
                        value, f'It costs {value}.', f'{item} price {place}')
        if kind == 1:
            value = f'{month} {day} at {hour}:{minute:02d}'
            return Fact('meeting', f'meeting with: {name}\nwhen: {value}\nwhere: {place}',
                        f'when the meeting with {name} is', value, f'The meeting is on {value}.',
                        f'{name} meeting schedule {place}')
        value = str(rng.randrange(1_200, 900_000))
        return Fact('city', f'town: {place}\npopulation: {value}', f'how many people live in {place}',
                    value, f'{place} has {value} residents.', f'{place} population')

    def _dialog(self, rng, language, fact):
        russian = language == 'ru'
        search = rng.random() < 0.5
        failed = rng.random() < 0.12
        file_name = f'{fact.file_stem}{rng.choice(("", "_new", "_2026", str(rng.randrange(2, 30))))}.txt'

        if search:
            question = (f'Найди в интернете, {fact.question}.' if russian
                        else f'Search the web and tell me {fact.question}.')
            result = ('error: tool failed' if failed else
                      f'1. {fact.query}\n{fact.record}')
            call = ToolCall('web_search', fact.query, result)
            failure = ('Поиск сейчас не сработал, поэтому точного ответа у меня нет.' if russian
                       else 'The search failed, so I do not have a reliable answer.')
            preamble = 'Сейчас поищу. ' if russian else 'Let me search. '
        else:
            question = (f'Открой файл {file_name} и скажи, {fact.question}.' if russian
                        else f'Open {file_name} and tell me {fact.question}.')
            result = f'error: no such path: {file_name}' if failed else fact.record
            call = ToolCall('read_file', file_name, result)
            failure = (f'Не удалось открыть {file_name}: такого файла нет. Проверьте имя.' if russian
                       else f'I could not open {file_name}: there is no such file. Please check the name.')
            preamble = 'Сейчас прочитаю. ' if russian else 'Let me read it. '

        turns = [Turn(USER, question),
                 ToolTurn(call, failure if failed else fact.answer, preamble if rng.random() < 0.3 else '')]
        if not failed and rng.random() < 0.25:
            turns += [Turn(USER, 'Повтори только значение.' if russian else 'Repeat just the value.'),
                      Turn(ASSISTANT, fact.value)]
        return turns
