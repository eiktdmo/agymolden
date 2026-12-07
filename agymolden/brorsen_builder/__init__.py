"""
External modular package for newBRORSEN calculations input building.
Decoupled from newBRORSEN wrapper engine script.
"""

from .dialog import BrorsenInputBuilderDialog
from .generator import BrorsenInputGenerator, BrorsenStage
from .schema import (
    COORD_UNITS,
    INTEGRAL_MODES,
    METHODS,
    OPTION_DEPENDENCIES,
    RUN_TYPES,
    SECTORS,
    UIOptionDef,
)

__all__ = [
    "UIOptionDef",
    "RUN_TYPES",
    "METHODS",
    "SECTORS",
    "INTEGRAL_MODES",
    "COORD_UNITS",
    "OPTION_DEPENDENCIES",
    "BrorsenStage",
    "BrorsenInputGenerator",
    "BrorsenInputBuilderDialog",
]
