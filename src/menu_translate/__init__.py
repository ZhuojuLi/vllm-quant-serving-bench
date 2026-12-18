"""Co-resident 20 GiB OCR + vLLM serving system and quantization benchmark analysis."""

from menu_translate.config import DEFAULT_CONFIG, get_runtime_config, load_runtime_config

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_CONFIG",
    "__version__",
    "get_runtime_config",
    "load_runtime_config",
]
