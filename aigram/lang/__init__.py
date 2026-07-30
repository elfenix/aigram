import importlib

from aigram.lang.base import LanguageModel, UnsupportedLanguageError

BUILTIN_LANGUAGES = {
    "c": "aigram.lang.c",
    "python": "aigram.lang.python",
}


def load_language_model(language: str, mode: str, lang_impl: str | None = None) -> LanguageModel:
    impl_path = lang_impl or BUILTIN_LANGUAGES.get(language.lower())
    if impl_path is None:
        raise UnsupportedLanguageError(
            f"no built-in support for {language!r}; pass --lang-impl <module> to provide one"
        )

    module = importlib.import_module(impl_path)
    factory = getattr(module, "get_mode_implementation", None)
    if factory is None:
        raise UnsupportedLanguageError(f"{impl_path!r} does not define get_mode_implementation()")

    model = factory(mode)
    if not isinstance(model, LanguageModel):
        raise UnsupportedLanguageError(
            f"{impl_path!r}.get_mode_implementation({mode!r}) did not return a valid LanguageModel"
        )
    return model
