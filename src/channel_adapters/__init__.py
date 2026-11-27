"""Channel adapters: ways to feed N-band imagery to an RGB-pretrained network."""

from .adapters import ADAPTERS, adapt_model, repeat_rescale
from . import adapters_overnight  # noqa: F401  (registers the parametrised option names)
from .models import build_model, first_layer_module, first_layer_name

__all__ = [
    "ADAPTERS",
    "adapt_model",
    "repeat_rescale",
    "build_model",
    "first_layer_module",
    "first_layer_name",
]
