import json
from importlib.resources import files

CATALOGUE = json.loads(files("steadyvec").joinpath("catalogue.json").read_text())
MODELS = CATALOGUE["models"]


def model_name(name):
    """The catalogue's name for a model, however it was written: "bge-m3", "BAAI/bge-m3" or "openrouter/baai/bge-m3".

    Names the catalogue doesn't know come back unchanged.
    """
    for known, model in MODELS.items():
        spellings = {known, *model["hosts"], *(host.split("/", 1)[1] for host in model["hosts"])}
        if name.lower() in {s.lower() for s in spellings}:
            return known
    return name


def dimensions(name):
    return MODELS.get(model_name(name), {}).get("dimensions")


def find_translators(main):
    """Known translators into the main model's space, most similar first."""
    found = [t for t in CATALOGUE["translators"] if t["to"] == model_name(main)]
    return sorted(found, key=lambda t: -t["similarity"])
