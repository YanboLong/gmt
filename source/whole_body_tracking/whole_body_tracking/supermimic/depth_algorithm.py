"""Compatibility import for :mod:`whole_body_tracking.supermimic.learning.depth_algorithm`.

Implementation lives in learning/. Keep this path for saved configs and callers.
"""

import importlib as _importlib
import sys as _sys

_implementation = _importlib.import_module(
    ".learning.depth_algorithm", __package__ or "whole_body_tracking.supermimic"
)
globals().update({key: value for key, value in vars(_implementation).items() if not key.startswith("__")})
_sys.modules[__name__] = _implementation
