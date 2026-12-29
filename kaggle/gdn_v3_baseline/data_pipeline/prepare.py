"""Materialises the text files of a recipe; files that already exist are kept."""
from .recipes import RECIPES
from .writer import CorpusWriter


def prepare(recipe, directory):
    """Returns (path, weight) for every source of the recipe, downloading what is missing."""
    directory.mkdir(parents=True, exist_ok=True)
    prepared = []
    for source in RECIPES[recipe]:
        path = directory / source.file_name
        if not path.is_file():
            CorpusWriter(path, source.byte_budget, source.shuffle_buffer).write(source.producer())
        prepared.append((path, source.weight))
    return prepared
