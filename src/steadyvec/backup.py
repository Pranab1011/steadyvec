from steadyvec.catalogue import find_translators, model_name
from steadyvec.models import EmbeddingModel
from steadyvec.providers import connect
from steadyvec.translators import Translator, connect_translator


class Backup:
    """Embeds text with a backup model and returns vectors that fit the main model's index.

    main and model are provider names such as "openai/text-embedding-3-small", or functions wrapped with
    embedding_model. translator is the address of a Hugging Face endpoint, or a function wrapped with
    translation_model. Leave it out if model is the same model from another provider.
    """

    def __init__(self, main, model, translator=None, api_key=None):
        main_name, backup_name = name_of(main), name_of(model)
        if callable(translator) and not isinstance(translator, Translator):
            raise TypeError("Wrap your translation function with @translation_model(from, to) first.")
        if isinstance(translator, str):
            translator = connect_translator(translator, backup_name, main_name)
        if translator is None and model_name(backup_name) != model_name(main_name):
            raise ValueError(missing_translator(backup_name, main_name))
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


def missing_translator(model, main):
    message = f"{model} and {main} are different models, so you need to pass a translator."
    known = find_translators(main)
    for translator in known:
        if translator["from"] == model_name(model):
            return f"{message} You could host this one: https://huggingface.co/{translator['repo']}"
    if known:
        message += f" We know of ones you could host from: {', '.join(t['from'] for t in known)}."
    return message
