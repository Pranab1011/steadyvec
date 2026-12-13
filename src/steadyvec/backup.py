from steadyvec.providers import connect
from steadyvec.translators import CATALOGUE, MODELS, Translator, find_translators, model_name


class Backup:
    """Embeds text with a backup model and returns vectors that fit the main model's index.

    Create it when your app starts, not during an outage: this is when the translator is downloaded.
    """

    def __init__(self, main, model=None, translator=None, api_key=None):
        self.main = main
        self.model = model or default_backup(main)
        source = translator or listed_translator(main, self.model)
        self.translate = Translator.load(source)
        check_fit(main, self.model, source, self.translate)
        self.embed = connect(self.model, api_key)

    def __call__(self, texts):
        return self.translate(self.embed(texts))


def default_backup(main):
    target = MODELS.get(model_name(main), {})
    if "default_backup" not in target:
        raise ValueError(f"No default backup for {main}. Pass model and translator.")
    return MODELS[target["default_backup"]]["hosts"][0]


def listed_translator(main, model):
    known = find_translators(main)
    for translator in known:
        if translator["from"] == model_name(model):
            return translator["repo"]
    sources = ", ".join(t["from"] for t in known) or "none"
    raise ValueError(f"No known translator from {model} to {main}. Known backups for it: {sources}. "
                     "To use your own, pass translator.")


def check_fit(main, model, source, translator):
    # A translator used backwards can still return vectors of the right length, so compare names as well.
    for listed in CATALOGUE["translators"]:
        if listed["repo"] == source and (model_name(model) not in (listed["from"], None)
                                         or model_name(main) not in (listed["to"], None)):
            raise ValueError(f"{source} goes from {listed['from']} to {listed['to']}. "
                             f"This needs one from {model} to {main}.")
    for host, actual, verb in ((model, translator.dimensions_in, "takes"), (main, translator.dimensions_out, "returns")):
        expected = MODELS.get(model_name(host), {}).get("dimensions", actual)
        if actual != expected:
            raise ValueError(f"{source} {verb} vectors of length {actual}, but {host} uses {expected}.")
