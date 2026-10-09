"""MDP terms for tracking tasks.

Do not eagerly ``from isaaclab.envs.mdp import *`` or import Articulation /
JointAction implementations here. Those load ``pxr`` and break Kit startup
when ``--viz kit`` launches SimulationApp after gym registration.
"""

from .commands import *  # noqa: F401, F403
from .curriculums import *  # noqa: F401, F403
from .events import *  # noqa: F401, F403
from .observations import *  # noqa: F401, F403
from .rewards import *  # noqa: F401, F403
from .terminations import *  # noqa: F401, F403

import isaaclab.envs.mdp as _isaaclab_mdp

_LAZY_LOCAL = {
    "MotionOffsetJointPositionAction": ".actions",
    "MotionOffsetJointPositionActionCfg": ".actions",
}


def __getattr__(name: str):
    if name in _LAZY_LOCAL:
        from importlib import import_module

        mod = import_module(_LAZY_LOCAL[name], __name__)
        value = getattr(mod, name)
        globals()[name] = value
        return value
    return getattr(_isaaclab_mdp, name)
