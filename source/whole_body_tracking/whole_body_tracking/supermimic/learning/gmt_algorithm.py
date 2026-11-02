"""GMT-protocol variants: conditioned dynamics, recorded kicks and FSQ actors."""

import torch

from .algorithm import SuperMimic
from .depth_algorithm import DepthSuperMimic
from .gmt_models import GmtCritic, GmtMotionPolicy, GmtTerrainCritic, GmtTerrainMotionPolicy
from ..mdp.gmt_randomization import advance_push, apply_velocity_push, push_interval_steps


class GmtAlgorithmMixin:
    def __init__(
        self,
        *args,
        push_enabled=True,
        push_interval_s=(3.0, 5.0),
        push_velocity=(0.5, 0.5, 0.2, 0.52, 0.52, 0.78),
        **kwargs,
    ):
        self.push_enabled = bool(push_enabled)
        self.push_interval_s = tuple(push_interval_s)
        self.push_velocity = tuple(push_velocity)
        super().__init__(*args, **kwargs)
        push_interval_steps(self.math.dt, self.push_interval_s)

    def actor_goal(self, state, reference_window):
        return self.math.actor_goal(state, reference_window[..., : self.cfg.future_frames, :])

    def critic_goal(self, state, reference_window):
        return self.math.critic_goal(state, reference_window[..., : self.cfg.future_frames, :])

    def apply_push(self, state, push):
        return state if push is None else apply_velocity_push(state, push, self.math.layout)

    def transition_state(self, state, batch, step=None):
        push = batch["push"] if step is None else batch["push"][:, step]
        return self.apply_push(state, push)

    def imagination_pushes(self, seed):
        if not self.push_enabled:
            return [None] * self.cfg.horizon
        countdown = seed["push_countdown"].clone()
        result = []
        for _ in range(self.cfg.horizon):
            push, countdown = advance_push(
                countdown, dt=self.math.dt, interval_s=self.push_interval_s, velocity=self.push_velocity
            )
            result.append(push)
        return result


class GmtSuperMimic(GmtAlgorithmMixin, SuperMimic):
    actor_type, critic_type = GmtMotionPolicy, GmtCritic

    @torch.no_grad()
    def observe_transition(self, transition):
        self.world.observe(
            self.transition_state(transition["state"], transition),
            transition["action"],
            transition["context"],
            transition["next_state"],
            valid=transition.get("physics_valid"),
        )

    def imagination_reward_terms(self, seed, state, action, next_state, reference, context):
        if "recovering" not in seed:
            return super().imagination_reward_terms(seed, state, action, next_state, reference, context)
        return self._reward_terms(state, action, next_state, reference, context, recovering=seed["recovering"])

    def imagination_continuation(self, seed, state, reference):
        if "recovering" not in seed:
            return super().imagination_continuation(seed, state, reference)
        episode_step = seed["episode_step"][None] + torch.arange(self.cfg.horizon, device=state.device)[:, None]
        return self._continuation(state, reference, recovering=seed["recovering"], episode_step=episode_step)


class GmtDepthSuperMimic(GmtAlgorithmMixin, DepthSuperMimic):
    actor_type, critic_type = GmtTerrainMotionPolicy, GmtTerrainCritic

    def target_reference_count(self):
        return self.cfg.horizon + self.cfg.future_frames + 1

    def critic_reference_windows(self, raw_refs, targets):
        # The actor keeps the original style command. Privileged critic goals use
        # the SAME adapted reference as reset/reward, including future torso FK.
        return targets

    def initialize_flat(self, path, expected_contract=None):
        raise ValueError(
            "GMT depth variants start fresh or resume their own checkpoint; flat_checkpoint is unsupported"
        )
