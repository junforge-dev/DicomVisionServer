"""Pseudocolor preset adapter backed by radforge_core.pseudocolor."""

from radforge_core.pseudocolor import (  # noqa: F401
    DEFAULT_PSEUDOCOLOR_PRESET,
    PSEUDOCOLOR_REGISTRY_VERSION,
    PseudocolorDefinition,
    apply_pseudocolor,
    build_lut,
    normalize_pseudocolor_preset,
    pseudocolor_background_color,
    pseudocolor_definition,
)
