"""Online depth perception, articulated dynamics and policy in one learning loop."""

import torch

from ..task_config.mdp import bind_world_error_scales

from .algorithm import SuperMimic
from ..mdp.depth_camera import LocalMapCfg
from ..mdp.depth_geometry import query_depth_map
from .depth_models import DepthMapRefiner, TerrainCritic, TerrainMotionPolicy, TerrainWorldModel, masked_map_loss
from ..mdp.geometry import heading, quat_inv, quat_mul, rotate, unit_quat
from ..mdp.terrain_reference import TerrainReferenceAdapter


def identity_pose(value):
    pose = value.new_zeros((len(value), 7))
    pose[:, 6] = 1
    return pose


def predicted_query_pose(seed_root, root, seed_query):
    """Advance estimated capture-relative pose by MODEL motion, not real odometry.

    Absolute simulator translations cancel. At rollout entry this returns the
    deployable odometry estimate exactly, including its errors.
    """
    delta = rotate(quat_inv(heading(unit_quat(seed_root[:, 3:7]))), root[:, :3] - seed_root[:, :3])
    position = seed_query[:, :3] + rotate(seed_query[:, 3:7], delta)
    rotation = quat_mul(
        seed_query[:, 3:7],
        quat_mul(quat_inv(heading(unit_quat(seed_root[:, 3:7]))), heading(unit_quat(root[:, 3:7]))),
    )
    return torch.cat((position, unit_quat(rotation)), -1)


class DepthSuperMimic(SuperMimic):
    world_type, actor_type, critic_type = TerrainWorldModel, TerrainMotionPolicy, TerrainCritic

    def __init__(self, math, cfg, terrain, *, boundary_margin=0.5):
        bind_world_error_scales(math, cfg)
        cfg.validate()
        if cfg.algorithm_revision != 4 or cfg.explicit_integration:
            raise ValueError("Depth training requires revision 4 direct-delta dynamics")
        self.math, self.cfg, self.terrain = math, cfg, terrain
        self.boundary_margin = float(boundary_margin)
        self.map_cfg = LocalMapCfg()
        terrain_dim = 2 * self.map_cfg.ny * self.map_cfg.nx
        device = math.default_q.device
        self.world = self.world_type(math, cfg, terrain_dim).to(device)
        self.actor = self.actor_type(math, cfg, terrain_dim).to(device)
        self.critic = self.critic_type(math, cfg, terrain_dim).to(device)
        self.perception = DepthMapRefiner(cfg.perception_width, cfg.perception_max_residual).to(device)
        self.world_optimizer = torch.optim.Adam(self.world.parameters(), lr=cfg.learning_rate)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=cfg.learning_rate, betas=(0.9, 0.95))
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=cfg.learning_rate)
        self.perception_optimizer = torch.optim.Adam(self.perception.parameters(), lr=cfg.learning_rate)
        self.adapter = TerrainReferenceAdapter(math, terrain)
        self.last_imagination_known = 0.0
        self.configure_kernels()

    def kernel_methods(self):
        methods = super().kernel_methods()
        methods.update(
            ground_features=self.ground_features,
            perception_forward=self.perception_forward,
            perception_loss=self.perception_loss,
        )
        return methods

    def set_iteration(self, iteration):
        lr = super().set_iteration(iteration)
        for group in self.perception_optimizer.param_groups:
            group["lr"] = lr
        return lr

    def ground_features(self, state, ids):
        root = self.math.layout.unpack(state)[2]
        return self.terrain.scan(root, ids).flatten(1)

    def camera_features(self, projected, query_pose):
        refined = self.perception_forward(projected)
        return query_depth_map(refined, identity_pose(query_pose), query_pose, self.map_cfg).flatten(1)

    def perception_forward(self, projected):
        # Retain fp32 height regression and geometry under MLP mixed precision.
        return self.perception(projected.float())

    def perception_loss(self, projected, map_pose, terrain_ids, *, return_weight=False):
        prediction = self.perception_forward(projected)
        # Supervision uses the camera CAPTURE pose and only observed cells.
        with torch.no_grad():
            truth = self.terrain.scan(map_pose, terrain_ids)
        result = masked_map_loss(prediction, -truth[:, 0], truth[:, 1], return_weight=return_weight)
        known = prediction[:, 1].mean()
        if return_weight:
            loss, weight = result
            return loss, known, weight
        return result, known

    @torch.no_grad()
    def collect_action(self, state, history, reference, depth_map, query_pose):
        goal = self.actor_goal(state, reference)
        self.actor.obs_norm.update(history[:, -1])
        self.actor.goal_norm.update(goal)
        observed = self.camera_features(depth_map, query_pose)
        return self.actor(history, goal, observed)

    def terminal_value(self, state, reference, goal, context, ids):
        features = self.math.critic_features(state, reference, goal, context)
        return self.critic(features, self.ground_features(state, ids))

    def raw_references(self, bank, motion, frame, count, origin):
        refs, valid = bank.frames(motion, frame, count)
        return self.adapter.align(refs, origin), valid

    @torch.no_grad()
    def target_references(self, bank, motion, frame, count, origin, ids):
        padding = self.cfg.reference_padding
        refs, _ = self.raw_references(bank, motion, frame - padding, count + 2 * padding, origin)
        return self.adapter.adapt(refs, ids, trim=padding)

    @torch.no_grad()
    def observe_transition(self, transition):
        state = self.transition_state(transition["state"], transition)
        self.world.observe(
            state,
            transition["action"],
            transition["context"],
            transition["next_state"],
            self.ground_features(state, transition["terrain_id"]),
            valid=transition.get("physics_valid"),
        )

    def world_loss(self, batch, references=None):
        state = batch["state"][:, 0]
        total = state.new_zeros(())
        scale = torch.maximum(self.world.output_norm.std(), self.math.error_floor)
        errors = []
        for t in range(self.cfg.world_window):
            state = self.transition_state(state, batch, t)
            ground = self.ground_features(state, batch["terrain_id"][:, t])
            state = self.world(state, batch["action"][:, t], batch["context"][:, t], ground)
            state = torch.cat(
                (
                    state[..., : self.math.layout.physical_dim],
                    batch["next_state"][:, t, self.math.layout.physical_dim :],
                ),
                -1,
            )
            error = (self.math.delta(batch["next_state"][:, t], state) / scale).square().mean(-1)
            total = total + (error * batch["valid"][:, t]).sum()
            errors.append(error)
            if t + 1 < self.cfg.world_window:
                state = torch.where(batch["valid"][:, t + 1, None], state, batch["state"][:, t + 1])
        last = batch["valid"][:, -1]
        first = batch["valid"][:, 0]
        error_first = (errors[0] * first).sum() / first.sum().clamp_min(1)
        return total / len(state), error_first, (errors[-1] * last).sum() / last.sum().clamp_min(1)

    def fit_world(self, replay, bank=None):
        metrics = super().fit_world(replay, bank)
        values = []
        for _ in range(self.cfg.perception_updates):
            batch = replay.seeds(self.cfg.perception_batch_size, 1, self.math.default_q.device)
            loss, known, weight = self._perception_loss(
                batch["depth_map"], batch["map_pose"], batch["terrain_id"], return_weight=True
            )
            self.perception_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = self._step(self.perception, self.perception_optimizer)
            # The optimizer retains its per-update objective. The RMSE pools
            # observed supervised cells, not updates with unequal visibility.
            weight = weight.detach()
            values.append(
                torch.stack((loss.detach(), known.detach(), norm, loss.detach() * weight.clamp_min(1), weight))
            )
        loss, known, norm, error_sum, weight = torch.stack(values).sum(0).tolist()
        metrics.update(
            perception_loss=loss / len(values),
            perception_known_fraction=known / len(values),
            perception_grad_norm=norm / len(values),
            perception_supervised_weight=weight,
        )
        if weight:
            metrics["perception_rmse_m"] = (error_sum / weight) ** 0.5
        return metrics

    @torch.no_grad()
    def prediction_metrics(self, batch):
        state = batch["state"][:, 0]
        sizes = (3, 3, 3, 3, self.math.layout.joints, self.math.layout.joints)
        scale = torch.cat([
            state.new_full((n,), v)
            for n, v in zip(sizes, self.math.mdp_cfg.world_error.prediction_scales, strict=True)
        ])
        values = {}
        for step in range(self.cfg.world_window):
            state = self.transition_state(state, batch, step)
            state = self.world(
                state,
                batch["action"][:, step],
                batch["context"][:, step],
                self.ground_features(state, batch["terrain_id"][:, step]),
            )
            valid = batch["valid"][:, step]
            if step in (0, self.cfg.world_window - 1):
                count = int(valid.sum())
                error = (self.math.delta(batch["next_state"][:, step], state) / scale).square().mean(-1)
                if count:
                    if step == 0:
                        values["world_prediction_nse_first"] = error[valid].mean().item()
                    if step == self.cfg.world_window - 1:
                        values["world_prediction_nse_last"] = error[valid].mean().item()
                if step == self.cfg.world_window - 1:
                    values["world_prediction_windows"] = count
        return values

    @torch.no_grad()
    def prepare_seed(self, seed, bank):
        reference, _ = bank.frames(seed["history_motion"], seed["history_frame"], 1)
        reference = self.adapter.align(reference.squeeze(-2), seed["reference_origin"])
        seed["history"] = self._history_observation(seed["history_state"], seed["history_context"], reference)
        # Recompute with the current perception weights; replay stores geometric
        # measurements, never stale learned latents or GT actor inputs.
        seed["perceived_map"] = self._perception_forward(seed["depth_map"])

    def imag_step(
        self, state, history, context, goal, next_reference, ids, seed_root, seed_query, perceived_map, push=None
    ):
        root = self.math.layout.unpack(state)[2]
        query = predicted_query_pose(seed_root, root, seed_query)
        observed = query_depth_map(perceived_map, identity_pose(query), query, self.map_cfg)
        action = self.actor(history, goal, observed.flatten(1))
        pushed = self.apply_push(state, push)
        next_state = self.world(pushed, action, context, self.ground_features(pushed, ids))
        observation = self.math.noisy_observation(next_state, context, next_reference)
        return next_state, action, torch.cat((history[:, 1:], observation[:, None]), 1), observed[:, 1].mean()

    def target_reference_count(self):
        return self.cfg.horizon + 1

    def imagine(self, seed, bank):
        cfg = self.cfg
        state, context, history = seed["state"], seed["context"], seed["history"]
        ids, origin = seed["terrain_id"], seed["reference_origin"]
        refs, valid = self.raw_references(
            bank, seed["motion"], seed["frame"], cfg.horizon + cfg.future_frames + 1, origin
        )
        targets = self.target_references(
            bank, seed["motion"], seed["frame"], self.target_reference_count(), origin, ids
        )
        states, actions, known = [state], [], []
        pushes = self.imagination_pushes(seed)
        seed_root = self.math.layout.unpack(state)[2]
        for t in range(cfg.horizon):
            goal = self._actor_goal(state, refs[:, t : t + 1 + cfg.future_frames])
            state, action, history, coverage = self._imag_step(
                state,
                history,
                context,
                goal,
                refs[:, t + 1],
                ids,
                seed_root,
                seed["query_pose"],
                seed["perceived_map"],
                pushes[t],
            )
            states.append(state)
            actions.append(action)
            known.append(coverage.detach())
        self.last_imagination_known = torch.stack(known).mean().item()
        states, actions = torch.stack(states), torch.stack(actions)
        contexts = context.unsqueeze(0).expand(cfg.horizon + 1, -1, -1)
        references = targets[:, : cfg.horizon + 1].transpose(0, 1)
        terms = self._reward_terms(states[:-1], actions, states[1:], references[1:], contexts[:-1])
        active = valid[:, 1 : cfg.horizon + 1].T
        reward = sum(terms.values()) * active
        root = self.math.layout.unpack(states[1:])[2]
        raw_root = self.math.layout.unpack(refs[:, 1 : cfg.horizon + 1].transpose(0, 1))[2]
        outside = self.terrain.outside_bounds(root[..., :2], ids[None], margin=self.boundary_margin)
        outside |= self.terrain.outside_bounds(raw_root[..., :2], ids[None], margin=self.boundary_margin)
        cont = self._continuation(states[1:], references[1:]) * active * ~outside
        terminal_goal = self._critic_goal(states[-1], self.critic_reference_windows(refs, targets)[:, cfg.horizon :])
        terminal_value = self._terminal_value(states[-1], references[-1], terminal_goal, context, ids)
        loss, before, survival = self._rollout_objective(reward, cont, terminal_value)
        data = dict(
            critic_inputs=tuple(v.detach() for v in (states, refs, targets, context, ids)),
            rewards=reward.detach(),
            continuation_steps=cont.detach(),
            valid=active,
            survival=survival.detach(),
            objective=-loss.detach(),
            reward_mean=reward.detach().mean(),
            action_abs_mean=actions.detach().abs().mean(),
            **{"return": (before * reward).detach().sum(0).mean()},
            continuation=cont.detach().mean(),
            reward_terms={name: (value.detach() * active).mean() for name, value in terms.items()},
        )
        return loss, data

    def critic_reference_windows(self, raw_refs, targets):
        return raw_refs

    @torch.no_grad()
    def critic_batch(self, inputs, *, max_states=32768):
        states, raw_refs, targets, context, ids = inputs
        windows = (
            self.critic_reference_windows(raw_refs, targets)
            .unfold(1, self.cfg.future_frames + 1, 1)
            .movedim(-1, -2)
            .transpose(0, 1)
        )
        features = []
        chunk_steps = max(1, max_states // states.shape[1])
        for start in range(0, len(states), chunk_steps):
            end = min(start + chunk_steps, len(states))
            window = windows[start:end]
            goal = self._critic_goal(states[start:end], window)
            value = self._critic_features(
                states[start:end], targets[:, start:end].transpose(0, 1), goal, context.expand(end - start, -1, -1)
            )
            ground = self._ground_features(states[start:end].flatten(0, 1), ids.expand(end - start, -1).flatten())
            features.append(torch.cat((value, ground.reshape(end - start, len(ids), -1)), -1))
        return torch.cat(features)

    def improve_policy(self, replay, bank):
        metrics = super().improve_policy(replay, bank)
        metrics["imagination_known_fraction"] = self.last_imagination_known
        metrics["reference_ik_error_m"] = self.adapter.last_metrics["ik_position_residual_m"].item()
        metrics["reference_foot_clearance_m"] = self.adapter.last_metrics["minimum_foot_clearance_m"].item()
        return metrics

    def state_dict(self):
        return dict(
            super().state_dict(),
            perception=self.perception.state_dict(),
            perception_optimizer=self.perception_optimizer.state_dict(),
        )

    def initialize_flat(self, path, expected_contract=None):
        """Copy compatible flat weights into expanded inputs, without optimizer state."""
        checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        source_cfg = checkpoint.get("config", {})
        if checkpoint.get("format_version") != 2 or source_cfg.get("algorithm_revision") != 4:
            raise ValueError("Flat initialization requires format 2 / algorithm revision 4")
        if source_cfg.get("explicit_integration", False):
            raise ValueError("Flat initialization requires direct-delta dynamics")
        if checkpoint.get("contract", {}).get("task") != "Tracking-Flat-A3U-SuperMimic-v0":
            raise ValueError("flat_checkpoint must be an A3U flat SuperMimic checkpoint")
        from ..protocol import asset_hashes_match

        if not asset_hashes_match(self.math.kinematics.asset_hash, checkpoint["contract"]["asset_hash"]):
            raise ValueError("Flat initialization robot asset mismatch")
        if expected_contract is not None:
            from ..task_config.mdp import resolve_mdp_cfg

            saved_contract, expected_contract = dict(checkpoint["contract"]), dict(expected_contract)
            saved_mdp = resolve_mdp_cfg(saved_contract.get("mdp_configuration"))
            saved_mdp.world_error.prediction_scales = self.math.mdp_cfg.world_error.prediction_scales
            saved_contract["mdp_configuration"] = saved_mdp.to_dict()
            expected_contract["mdp_configuration"] = self.math.mdp_cfg.to_dict()
            if saved_contract != expected_contract:
                raise ValueError("Flat initialization robot/observation contract mismatch")
        for field in (
            "world_hidden",
            "encoder_hidden",
            "decoder_hidden",
            "critic_hidden",
            "history_length",
            "future_frames",
            "latent_dim",
        ):
            old, new = source_cfg.get(field), getattr(self.cfg, field)
            if isinstance(new, tuple):
                old = tuple(old) if old is not None else None
            if old != new:
                raise ValueError(f"Flat initialization configuration mismatch: {field}")
        # Validate every module before changing live parameters.
        restored = {}
        for name in ("world", "actor", "critic"):
            module = getattr(self, name)
            current = {key: value.clone() for key, value in module.state_dict().items()}
            old = checkpoint["algorithm"][name]
            for key, value in old.items():
                if key not in current:
                    raise ValueError(f"Unrecognized flat checkpoint field: {name}.{key}")
                target = current[key]
                if key in {"math.default_q", "math.lower", "math.upper"} and not torch.equal(target.cpu(), value):
                    raise ValueError(f"Flat initialization robot parameters differ: {key}")
                if target.shape == value.shape:
                    target.copy_(value)
                elif (
                    target.ndim == value.ndim
                    and target.shape[:-1] == value.shape[:-1]
                    and target.shape[-1] > value.shape[-1]
                ):
                    target[..., : value.shape[-1]].copy_(value)
                else:
                    raise ValueError(f"Flat initialization architecture mismatch: {name}.{key}")
            restored[name] = current
        for name, state in restored.items():
            getattr(self, name).load_state_dict(state)
