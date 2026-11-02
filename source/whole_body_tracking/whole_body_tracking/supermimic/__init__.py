"""SuperMimic's simulator-independent learning components and runtime helpers."""

import sys as _sys

from . import metrics, protocol

# These aliases contain only stdlib helpers. Importing shared MDP code must not
# load learning algorithms, torch, USD, or IsaacLab through package initialization.
convergence = metrics
asset_compat = gmt_contract = protocol
_sys.modules[__name__ + ".convergence"] = metrics
_sys.modules[__name__ + ".asset_compat"] = protocol
_sys.modules[__name__ + ".gmt_contract"] = protocol
