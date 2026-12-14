from steadyvec.catalogue import MODELS, find_translators, model_name
from steadyvec.models import EmbeddingModel
from steadyvec.providers import connect
from steadyvec.translators import Translator, load_translator


class Backup:
    """Embeds text with a backup model and returns vectors that fit the main model's index.

    main and model are provider names such as "openai/text-embedding-3-small", or functions wrapped with
    embedding_model. translator is a Hugging Face repo, an .onnx file, or a function wrapped with translation_model.
    Leave out model and translator to use the defaults. If model is the same model from another provider, nothing
    is translated.

    Create it when your app starts, not during an outage: this is when the translator is downloaded.
    """

    def __init__(self, main, model=None, translator=None, api_key=None):
        main_name = name_of(main)
        model = model or default_backup(main_name)
        backup_name = name_of(model)
        if callable(translator) and not isinstance(translator, Translator):
            raise TypeError("Wrap your translation function with @translation_model(from, to) first.")

        same_model = model_name(backup_name) == model_name(main_name)
        if not isinstance(translator, Translator) and not (same_model and translator is None):
            location = translator or listed_translator(main_name, backup_name)
            translator = load_translator(location, backup_name, main_name)
        if translator and (translator.source, translator.target) != (model_name(backup_name), model_name(main_name)):
            raise ValueError(f"This translator goes from {translator.source} to {translator.target}, "
                             f"but you need one from {backup_name} to {main_name}.")
        self.translate = translator
        self.embed = model if isinstance(model, EmbeddingModel) else connect(model, api_key)

    def __call__(self, texts):
        vectors = self.embed(texts)
        return self.translate(vectors) if self.translate else vectors


def name_of(model):
    if isinstance(model, EmbeddingModel):
        return model.name
    if callable(model):
        raise TypeError("Wrap your embedding function with @embedding_model(name) first, so we know which model it is.")
    return model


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
