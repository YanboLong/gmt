"""Use bounded CCD temporary storage only inside the GMT physics step."""

from isaaclab_newton.physics.mjwarp_manager import NewtonMJWarpManager
from mujoco_warp._src import collision_driver

from whole_body_tracking.supermimic.mujoco_ccd import convex_narrowphase


class NewtonGmtMJWarpManager(NewtonMJWarpManager):
    @classmethod
    def _step_solver(cls, state_0, state_1, control, contacts, substep_dt):
        # Upstream has no callback for narrowphase workspace allocation. Scope
        # this replacement to graph construction/eager stepping, restoring it
        # even on errors. CUDA graph replay requires no Python callback.
        original = collision_driver.convex_narrowphase
        try:
            collision_driver.convex_narrowphase = convex_narrowphase
            super()._step_solver(state_0, state_1, control, contacts, substep_dt)
        finally:
            collision_driver.convex_narrowphase = original
