"""Autoregressive compact model fitting and critic-bootstrapped analytic policy gradients."""

import torch
import torch.nn.functional as F

from .models import Critic, MotionPolicy, WorldModel, frozen


def lambda_returns(rewards, discounts, values, gamma, lam):
    with torch.no_grad():
        result = torch.empty_like(rewards)
        future = values[-1]
        for t in range(len(rewards) - 1, -1, -1):
            future = rewards[t] + gamma * discounts[t] * ((1 - lam) * values[t + 1] + lam * future)
            result[t] = future
    return result


class SuperMimic:
    def __init__(self, math, cfg):
        cfg.validate()
        if cfg.algorithm_revision != 4 or cfg.explicit_integration:
            raise ValueError("Training requires revision 4 direct-delta dynamics; old actors remain exportable")
        self.math, self.cfg = math, cfg
        self.world = WorldModel(math, cfg).to(math.default_q.device)
        self.actor = MotionPolicy(math, cfg).to(math.default_q.device)
        self.critic = Critic(math, cfg).to(math.default_q.device)
        self.world_optimizer = torch.optim.Adam(self.world.parameters(), lr=cfg.learning_rate)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=cfg.learning_rate, betas=(0.9, 0.95))
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=cfg.learning_rate)
        self._world_loss, self._imag_step, self._reward_terms = self.world_loss, self.imag_step, math.reward_terms
        self._critic_features = math.critic_features
        if cfg.compile_kernels:
            self._world_loss = torch.compile(self.world_loss, backend=cfg.compile_backend)
            self._imag_step = torch.compile(self.imag_step, backend=cfg.compile_backend)
            self._reward_terms = torch.compile(math.reward_terms, backend=cfg.compile_backend)
            self._critic_features = torch.compile(math.critic_features, backend=cfg.compile_backend)

    def set_iteration(self, iteration):
        lr = self.cfg.learning_rate * self.cfg.lr_factor(iteration)
        for opt in (self.world_optimizer, self.actor_optimizer, self.critic_optimizer):
            for group in opt.param_groups:
                group["lr"] = lr
        return lr

    def world_loss(self, batch, references=None):
        state = batch["state"][:, 0]
        total = state.new_zeros(())
        scale = torch.maximum(self.world.output_norm.std(), self.math.error_floor)
        errors = []
        for t in range(self.cfg.world_window):
            state = self.world(state, batch["action"][:, t], batch["context"][:, t])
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
        # vibed backpropagates the SUM over rollout time, averaged over windows.
        # Logging exposes this time sum (Eq. 1), with a separate per-step diagnostic.
        loss = total / batch["state"].shape[0]
        last = batch["valid"][:, -1]
        error_last = (errors[-1] * last).sum() / last.sum().clamp_min(1)
        return loss, errors[0].mean(), error_last

    def fit_world(self, replay, bank=None):
        losses = []
        for _ in range(self.cfg.world_batches):
            batch = replay.windows(self.cfg.world_batch_size, self.cfg.world_window, self.math.default_q.device)
            loss, error_first, error_last = self._world_loss(batch)
            self.world_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = self._step(self.world, self.world_optimizer)
            losses.append(torch.stack((loss.detach(), error_first.detach(), error_last.detach(), grad_norm)))
        loss, first, last, grad_norm = torch.stack(losses).mean(0).tolist()
        return dict(
            world_loss=loss,
            world_loss_per_step=loss / self.cfg.world_window,
            state_loss=loss,
            world_error_first=first,
            world_error_last=last,
            world_grad_norm=grad_norm,
        )

    @torch.no_grad()
    def prediction_metrics(self, batch):
        """Paper Fig. 3 protocol: state-only autoregressive error on online rollouts.

        Fixed GMT nominal scales replace the changing training output std. The paper
        does not publish its nominal numbers, so record ours rather than claiming
        numerical equivalence to its curve. Evaluate before fitting this batch.
        """
        state = batch["state"][:, 0]
        sizes = (3, 3, 3, 3, self.math.layout.joints, self.math.layout.joints)
        scale = torch.cat([state.new_full((n,), v) for n, v in zip(sizes, self.cfg.world_error_scales, strict=True)])
        values = {}
        for step in range(self.cfg.world_window):
            state = self.world(state, batch["action"][:, step], batch["context"][:, step])
            valid = batch["valid"][:, step]
            if step in (0, self.cfg.world_window - 1):
                count = int(valid.sum())
                error = (self.math.delta(batch["next_state"][:, step], state) / scale).square().mean(-1)
                if count:
                    value = error[valid].mean().item()
                    if step == 0:
                        values["world_prediction_nse_first"] = value
                    if step == self.cfg.world_window - 1:
                        values["world_prediction_nse_last"] = value
                if step == self.cfg.world_window - 1:
                    values["world_prediction_windows"] = count
        return values

    def imag_step(self, state, history, context, goal, next_reference):
        action = self.actor(history, goal)
        next_state = self.world(state, action, context)
        observation = self.math.noisy_observation(next_state, context, next_reference)
        return next_state, action, torch.cat((history[:, 1:], observation[:, None]), 1)

    def imagine(self, seed, bank):
        cfg = self.cfg
        state, context, history = seed["state"], seed["context"], seed["history"]
        refs, valid = bank.frames(seed["motion"], seed["frame"], cfg.horizon + cfg.future_frames + 1)
        states, actions = [state], []
        for t in range(cfg.horizon):
            goal = self.math.goal(refs[:, t], refs[:, t + 1 : t + 1 + cfg.future_frames])
            state, action, history = self._imag_step(state, history, context, goal, refs[:, t + 1])
            states.append(state)
            actions.append(action)
        terminal_goal = self.math.goal(refs[:, cfg.horizon], refs[:, cfg.horizon + 1 :])
        states, actions = torch.stack(states), torch.stack(actions)
        contexts = context.unsqueeze(0).expand(cfg.horizon + 1, -1, -1)
        references = refs[:, : cfg.horizon + 1].transpose(0, 1)
        # Rewards need gradients through the entire imagined trajectory.
        reward_terms = self._reward_terms(states[:-1], actions, states[1:], references[1:], contexts[:-1])
        reward = sum(reward_terms.values())
        active = valid[:, 1 : cfg.horizon + 1].T
        reward = reward * active
        cont = self.math.continuation(states[1:], references[1:]) * active
        survival = torch.cumprod(cont, 0)
        before = torch.cat((torch.ones_like(survival[:1]), survival[:-1]), 0)
        discount = cfg.gamma ** torch.arange(cfg.horizon, device=state.device)
        # Only the terminal bootstrap enters the actor objective. Building FK
        # and critic graphs for all H+1 states needlessly retains their activations
        # alongside the BPTT graph (and can exhaust a 24 GiB GPU).
        terminal_features = self.math.critic_features(states[-1], references[-1], terminal_goal, context)
        terminal_value = self.critic(terminal_features)
        objective = (discount[:, None] * before * reward).sum(0)
        objective = objective + cfg.gamma**cfg.horizon * survival[-1] * terminal_value
        data = dict(
            # Goals are reference-only: recompute them after backward instead
            # of stacking another H*B*730 tensor while the actor graph is live.
            critic_inputs=tuple(value.detach() for value in (states, refs, context)),
            rewards=reward.detach(),
            continuation_steps=cont.detach(),
            valid=active,
            survival=survival.detach(),
        )
        data["objective"] = objective.detach().mean()
        data["reward_mean"] = reward.detach().mean()
        data["action_abs_mean"] = actions.detach().abs().mean()
        data["return"] = (before * reward).detach().sum(0).mean()
        data["continuation"] = cont.detach().mean()
        data["reward_terms"] = {name: (value.detach() * active).mean() for name, value in reward_terms.items()}
        return -objective.mean(), data

    @torch.no_grad()
    def critic_batch(self, inputs, *, max_states=32768):
        """Build training features after actor backward, with bounded FK workspace.

        Normalization still observes all H+1 states together, exactly as in
        vibed.policy_update. Chunking here changes only temporary FK storage.
        Compile each chunk's features while retaining the bounded workspace.
        """
        states, refs, context = inputs
        # Strided reference windows; no repeated H*K copy of the motion states.
        windows = refs.unfold(1, self.cfg.future_frames + 1, 1).movedim(-1, -2).transpose(0, 1)
        chunk_steps = max(1, max_states // states.shape[1])
        features = None
        for start in range(0, len(states), chunk_steps):
            end = min(start + chunk_steps, len(states))
            window = windows[start:end]
            goal = self.math.goal(window[..., 0, :], window[..., 1:, :])
            value = self._critic_features(
                states[start:end], window[..., 0, :], goal, context.expand(end - start, -1, -1)
            )
            if features is None:
                features = value.new_empty((len(states), *value.shape[1:]))
            features[start:end].copy_(value)
        return features

    def sample_valid_starts(self, replay, bank):
        """Match vibed's full-H seed distribution, with a bounded error for short data."""
        count = self.cfg.imagination_batch_size
        chunks, found = [], 0
        if not (bank.lengths > self.cfg.horizon).any():
            raise ValueError("No reference clip contains a full imagination horizon")
        for _ in range(128):
            sample = replay.seeds(2 * count, self.cfg.history_length, self.math.default_q.device)
            valid = sample["frame"] + self.cfg.horizon < bank.lengths[sample["motion"]]
            ids = valid.nonzero(as_tuple=True)[0][: count - found]
            if len(ids):
                chunks.append({key: value[ids] for key, value in sample.items()})
                found += len(ids)
            if found == count:
                return {key: torch.cat([chunk[key] for chunk in chunks]) for key in chunks[0]}
        raise RuntimeError("Replay has too few full-horizon starts; collect more transitions or use longer clips")

    def improve_policy(self, replay, bank):
        seed = self.sample_valid_starts(replay, bank)
        with torch.no_grad():
            history_ref, _ = bank.frames(seed["history_motion"], seed["history_frame"], 1)
            seed["history"] = self.math.noisy_observation(
                seed["history_state"], seed["history_context"], history_ref.squeeze(-2)
            )
        self.world.zero_grad(set_to_none=True)
        self.critic.zero_grad(set_to_none=True)
        self.actor_optimizer.zero_grad(set_to_none=True)
        with frozen(self.world, self.critic):
            loss, data = self.imagine(seed, bank)
            loss.backward()
        actor_grad_norm = self._step(self.actor, self.actor_optimizer, self.cfg.actor_grad_value)
        active = data["valid"].flatten()
        # Update from all H+1 imagined states AFTER the actor step, then compute
        # lambda targets with that same normalization, as in vibed.policy_update.
        features = self.critic_batch(data.pop("critic_inputs"))
        with torch.no_grad():
            critic_value_mean = self.critic(features[:-1]).flatten()[active].mean()
        self.critic.norm.update(features)
        with torch.no_grad():
            values = self.critic(features)
            targets = lambda_returns(
                data["rewards"], data["continuation_steps"], values, self.cfg.gamma, self.cfg.gae_lambda
            ).flatten()[active]
        features = features[:-1].flatten(0, 1)
        # Full-horizon replay seeds normally make every row valid. Keep a view
        # instead of copying the large H*B*914 tensor in that common case.
        if not active.all():
            features = features[active]
        losses, critic_grad_norms, loss_counts = [], [], []
        for _ in range(self.cfg.critic_epochs):
            permutation = torch.randperm(len(targets), device=seed["state"].device)
            for ids in permutation.tensor_split(min(self.cfg.critic_minibatches, len(targets))):
                value_loss = F.mse_loss(self.critic(features[ids]), targets[ids])
                self.critic_optimizer.zero_grad(set_to_none=True)
                value_loss.backward()
                critic_grad_norms.append(self._step(self.critic, self.critic_optimizer))
                losses.append(value_loss.detach())
                loss_counts.append(len(ids))
        value_error_sum = (torch.stack(losses) * loss.new_tensor(loss_counts)).sum()
        return dict(
            actor_loss=loss.item(),
            # Eq. 3 sums over time, then averages over rollout starts. Keep the
            # optimizer's existing per-transition reduction; only reporting changes.
            critic_loss=(value_error_sum / (self.cfg.critic_epochs * data["valid"].shape[1])).item(),
            critic_loss_per_step=(value_error_sum / sum(loss_counts)).item(),
            imagination_survival=data["survival"][-1].mean().item(),
            imagination_objective=data["objective"].item(),
            imagination_reward_mean=data["reward_mean"].item(),
            action_abs_mean=data["action_abs_mean"].item(),
            actor_grad_norm=actor_grad_norm.item(),
            critic_grad_norm=torch.stack(critic_grad_norms).mean().item(),
            critic_value_mean=critic_value_mean.item(),
            critic_target_mean=targets.mean().item(),
            imagination_return=data["return"].item(),
            imagination_continuation=data["continuation"].item(),
            **{f"imagination_reward/{name}": value.item() for name, value in data["reward_terms"].items()},
        )

    def _step(self, module, optimizer, clip_value=None):
        norm = torch.nn.utils.clip_grad_norm_(module.parameters(), self.cfg.max_grad_norm, error_if_nonfinite=True)
        if clip_value is not None:
            torch.nn.utils.clip_grad_value_(module.parameters(), clip_value)
        optimizer.step()
        return norm.detach()

    def state_dict(self):
        return {
            name: getattr(self, name).state_dict()
            for name in ("world", "actor", "critic", "world_optimizer", "actor_optimizer", "critic_optimizer")
        }

    def load_state_dict(self, data):
        for name, state in data.items():
            getattr(self, name).load_state_dict(state)
