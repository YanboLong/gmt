"""Simulator-independent task parameters, also usable by offline exporters."""

import sys as _sys

from . import mdp
from .mdp import SuperMimicMdpCfg

recovery = randomization = mdp
_sys.modules[__name__ + ".recovery"] = mdp
_sys.modules[__name__ + ".randomization"] = mdp

__all__ = ["SuperMimicMdpCfg"]
