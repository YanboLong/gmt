"""Compatibility import for :mod:`whole_body_tracking.supermimic.mdp.terrain_reference`.

Implementation lives in mdp/. Keep this path for saved configs and callers.
"""

import importlib as _importlib
import sys as _sys

_implementation = _importlib.import_module(
    ".mdp.terrain_reference", __package__ or "whole_body_tracking.supermimic"
)
globals().update({key: value for key, value in vars(_implementation).items() if not key.startswith("__")})
_sys.modules[__name__] = _implementation
