"""Learning algorithms and one shared agent-configuration module."""

import sys as _sys

from . import config

# Explicit aliases keep historical imports/pickles; no custom import hooks.
depth_config = gmt_config = config
_sys.modules[__name__ + ".depth_config"] = config
_sys.modules[__name__ + ".gmt_config"] = config
