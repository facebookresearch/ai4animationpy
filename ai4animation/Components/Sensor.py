# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""Base class and shared validation for geometry sensor components."""

import math

from ai4animation.Components.Component import Component
from ai4animation.Physics import CreateVector


def _PositiveVector(value, name):
    vector = CreateVector(value)
    if any(not math.isfinite(float(v)) or float(v) <= 0.0 for v in vector):
        raise ValueError(f"{name} must contain finite positive values.")
    return vector


def _PositiveInteger(value, name):
    numeric = float(value)
    if not math.isfinite(numeric) or not numeric.is_integer() or numeric <= 0.0:
        raise ValueError(f"{name} must be a positive integer.")
    return int(numeric)


class Sensor(Component):
    """Base component for cached geometry layouts and their latest values."""

    def __init__(self):
        self.Layout = None
        self.Values = None
