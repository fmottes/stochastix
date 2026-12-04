"""Utility functions for simulation analysis and neural network components."""

import importlib

from . import nn, visualization
from ._utils import (
    algebraic_sigmoid,
    rate_constant_conc_to_count,
)

__all__ = [
    'algebraic_sigmoid',
    'nn',
    'optimization',
    'rate_constant_conc_to_count',
    'visualization',
]


def __getattr__(name: str):
    if name == 'optimization':
        return importlib.import_module('.optimization', __name__)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


def __dir__() -> list[str]:
    return sorted(__all__)
