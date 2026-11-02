"""Collection / world fit / imagination loop and resumable, isolated checkpoints."""

import csv
import json
import statistics
import time
from collections import deque
from dataclasses import asdict
from pathlib import Path

import torch

from .learning.algorithm import SuperMimic
from .diagnostics import MotionStatistics, format_metrics
from .exporter import export_checkpoint
from .metrics import EPISODE_METRICS, SAMPLING_METRICS, TERMINATION_METRICS, TRACKING_METRICS
from .learning.replay import ReplayBuffer

FORMAT_VERSION = 2

REWARD_TERMS = (
    "motion_body_pos",
    "motion_body_ori",
    "motion_body_lin_vel",
    "motion_body_ang_vel",
    "motion_global_root_pos",
    "motion_global_root_ori",
    "action_rate_l2",
    "joint_limit",
)


class EpisodeStatistics:
    """RSL-RL semantics: accumulate across collection calls and log completed episodes only."""

    def __init__(self, num_envs, device, window=100, max_step_reward=0.1, reward_terms=REWARD_TERMS):
        self.returns = torch.zeros(num_envs, device=device)
        self.lengths = torch.zeros(num_envs, device=device)
        self.planned_lengths = torch.zeros(num_envs, device=device)
        self.terms = {name: torch.zeros(num_envs, device=device) for name in reward_terms}
        self.completed = {name: deque(maxlen=window) for name in ("return", "length", "failure", *reward_terms)}
        self.window, self.max_step_reward = window, max_step_reward
        self.tracking_sums = {}
        self.count = 0

    @torch.no_grad()
    def update(self, reward, terminated, truncated, terms, tracking=None, reasons=None, *, remaining_steps):
        # Freeze the denominator at episode entry, before early failure or auto-reset.
        # Training episodes start at sampled frames and may end at the time limit.
        self.planned_lengths.copy_(torch.where(self.lengths == 0, remaining_steps, self.planned_lengths))
        self.returns += reward
        self.lengths += 1
        for name, value in terms.items():
            self.terms[name] += value
        for name, source in EPISODE_METRICS.items():
            if tracking is not None and source in tracking:
                if name not in self.tracking_sums:
                    self.tracking_sums[name] = torch.zeros_like(self.returns)
                self.tracking_sums[name] += tracking[source]
        done = terminated | truncated
        if not done.any():
            return
        values = {"return": self.returns, "length": self.lengths, "failure": terminated.float(), **self.terms}
        values["normalized_return"] = self.returns / (self.max_step_reward * self.planned_lengths.clamp_min(1))
        values["planned_length"] = self.planned_lengths
        values.update(
            {f"motion/{name}": value / self.lengths.clamp_min(1) for name, value in self.tracking_sums.items()}
        )
        values.update({f"termination/{name}": value.float() for name, value in (reasons or {}).items()})
        completed_values = torch.stack([value[done] for value in values.values()]).cpu().tolist()
        for name, value in zip(values, completed_values, strict=True):
            self.completed.setdefault(name, deque(maxlen=self.window)).extend(value)
        self.count += len(completed_values[0])
        self.returns[done], self.lengths[done] = 0, 0
        for value in self.terms.values():
            value[done] = 0
        for value in self.tracking_sums.values():
            value[done] = 0

    def metrics(self):
        if not self.completed["return"]:
            return {}
        return {
            "mean_reward": statistics.mean(self.completed["return"]),
            "mean_episode_length": statistics.mean(self.completed["length"]),
            "episode_failure_rate": statistics.mean(self.completed["failure"]),
            "episode_normalized_return": statistics.mean(self.completed["normalized_return"]),
            "mean_episode_planned_length": statistics.mean(self.completed["planned_length"]),
            **{f"episode_reward/{name}": statistics.mean(self.completed[name]) for name in self.terms},
            **{
                name: statistics.mean(value)
                for name, value in self.completed.items()
                if name.startswith(("motion/", "termination/")) and value
            },
        }


def validate_checkpoint(checkpoint):
    if checkpoint.get("format_version") != FORMAT_VERSION:
        raise ValueError(
            "SuperMimic checkpoint version mismatch: v2 requires compact FK states and reference-only goals; "
            "v1 weights cannot be reused"
        )


def robot_contract(env):
    robot = env.scene["robot"]
    command = env.command_manager.get_term("motion")
    action = env.action_manager.get_term("joint_pos")
    result = {
        "format_version": FORMAT_VERSION,
        "asset_hash": env.supermimic_math.kinematics.asset_hash,
        "state_dim": env.supermimic_math.layout.state_dim,
        "root_velocity": "link_origin",
        "reward_body_velocity": env.supermimic_math.reward_body_velocity,
        "reference_velocity_override": command.cfg.reference_velocity,
        "joint_names": list(robot.joint_names[:env.supermimic_math.layout.action_dim]),
        "tracked_body_names": list(command.cfg.body_names),
        "action_scale": action._scale[0].tolist(),
        "step_dt": env.step_dt,
        "quaternion_order": "xyzw",
        "history_order": "oldest_to_newest",
        "observation_order": [
            "q_minus_default",
            "dq",
            "pelvis_angular_velocity",
            "projected_gravity",
            "previous_action",
            "reference_root_orientation_relative_to_robot_6d",
        ],
        "reference_order": [
            "root_displacement_in_reference_heading",
            "root_rotation_6d",
            "root_local_v",
            "root_local_omega",
            "q_minus_default",
            "dq_div_10",
        ],
        "reference_window": "t+1..t+K",
        "task": "Tracking-Flat-A3U-SuperMimic-v0",
    }
    if getattr(getattr(env, "cfg", None), "passive_foot", False):
        result.update(passive_foot=True, sim_joint_names=list(robot.joint_names),
                      fall_recovery=getattr(getattr(env, "cfg", None), "fall_recovery", False))
    return result


def validate_contract(actual, expected):
    # Historical checkpoints had these constants in source instead of metadata.
    # Fill only the new field; every existing robot/algorithm check stays strict.
    if "mdp_configuration" in actual or "mdp_configuration" in expected:
        from whole_body_tracking.supermimic.task_config.mdp import resolve_mdp_cfg

        actual, expected = dict(actual), dict(expected)
        actual["mdp_configuration"] = resolve_mdp_cfg(
            actual.get("mdp_configuration"), reward_configuration=actual.get("reward_configuration")
        ).to_dict()
        expected["mdp_configuration"] = resolve_mdp_cfg(
            expected.get("mdp_configuration"), reward_configuration=expected.get("reward_configuration")
        ).to_dict()
    if actual != expected:
        from whole_body_tracking.supermimic.protocol import asset_hashes_match

        different = [key for key in actual.keys() | expected.keys() if actual.get(key) != expected.get(key)]
        if "asset_hash" in different and asset_hashes_match(actual.get("asset_hash"), expected.get("asset_hash")):
            different.remove("asset_hash")
        if different:
            raise ValueError(f"Checkpoint robot/observation contract mismatch: {different}")


class PolicyHistory:
    def __init__(self, math, length, noisy=True, observation_fn=None):
        self.math, self.length, self.noisy = math, length, noisy
        self.value = None
        self.observation_fn = observation_fn or (math.noisy_observation if noisy else math.observation)

    def push(self, state, context, reference, reset=None):
        obs = self.observation_fn(state, context, reference)
        if self.value is None:
            self.value = obs[:, None].expand(-1, self.length, -1).clone()
        else:
            self.value = torch.cat((self.value[:, 1:], obs[:, None]), 1)
            if reset is not None:
                self.value[reset] = obs[reset, None]
        return self.value


class SuperMimicRunner:
    def __init__(self, env, cfg, log_dir):
        self.env, self.cfg, self.directory = env, cfg, Path(log_dir)
        self.directory.mkdir(parents=True, exist_ok=True)
        if self.directory.joinpath("metrics.csv").exists():
            raise FileExistsError(f"Refusing to overwrite an existing run: {self.directory}")
        self.command = env.command_manager.get_term("motion")
        self.command.return_sampler.gamma = cfg.gamma
        self.bank = self.command.reference_bank
        self.math = env.supermimic_math
        self.algorithm = self.make_algorithm()
        self.replay = self.make_replay()
        self.history = PolicyHistory(self.math, cfg.history_length, observation_fn=self.algorithm._history_observation)
        self.episodes = EpisodeStatistics(
            env.num_envs, env.device, cfg.episode_buffer_size, self.math.max_step_reward, self.math.reward_term_names
        )
        self.motion_stats = MotionStatistics(self.command.motion_files, env.num_envs, env.device)
        self.iteration = 0
        self.sim_steps = 0
        self.contract = self.make_contract()
        self.directory.joinpath("config.json").write_text(json.dumps(asdict(cfg), indent=2) + "\n")
        self.directory.joinpath("supermimic_contract.json").write_text(json.dumps(self.contract, indent=2) + "\n")
        self.obs = None

    def make_algorithm(self):
        return SuperMimic(self.math, self.cfg)

    def make_replay(self):
        return ReplayBuffer(
            self.cfg.replay_steps,
            self.env.num_envs,
            self.env.device if self.cfg.replay_device in {"gpu", "cuda"} else self.cfg.replay_device,
            extra_fields=("physics_valid",) if getattr(getattr(self.env, "cfg", None), "passive_foot", False) else (),
        )

    def make_contract(self):
        result = robot_contract(self.env)
        result["mdp_configuration"] = self.math.mdp_cfg.to_dict()
        return result

    def extra_metric_tags(self):
        if getattr(getattr(self.env, "cfg", None), "passive_foot", False):
            return {"termination/physics_invalid": "Episode_Termination/physics_invalid"}
        return {}

    def record_transition_metrics(self, transition):
        """Variant-specific counters, captured before auto-reset state is reused."""
        pass

    @torch.no_grad()
    def collect(self, steps):
        if self.obs is None:
            self.obs, _ = self.env.reset()
            ref, _ = self.bank.frames(self.command.motion_indices, self.command.time_steps, 1)
            self.history.push(self.obs["state"], self.obs["context"], ref[:, 0])
        rewards = []
        failed, ended, tracking, joint_errors = [], [], [], []
        for _ in range(steps):
            remaining_steps = self.command.motion_lengths[self.command.motion_indices] - self.command.time_steps - 1
            if "time_out" in self.env.termination_manager.active_terms:
                remaining_steps = torch.minimum(
                    remaining_steps, self.env.max_episode_length - self.env.episode_length_buf
                )
            reference, _ = self.bank.frames(
                self.command.motion_indices, self.command.time_steps, self.cfg.future_frames + 1
            )
            action = self.algorithm._collect_action(self.obs["state"], self.history.value, reference)
            # vibed uses the executed noisy action in both simulator history and
            # dynamics replay. Imagined rollouts remain deterministic.
            action = (action + self.cfg.action_noise * torch.randn_like(action)).clamp(-20, 20)
            self.obs, reward, terminated, truncated, _ = self.env.step(action)
            # Includes the terminal physics state and context, never the reset observation.
            transition = dict(self.env.supermimic_transition)
            self.record_transition_metrics(transition)
            done = transition["terminated"] | transition["truncated"]
            self.motion_stats.update(
                transition["motion"],
                transition["terminated"],
                transition["truncated"],
                self.env.supermimic_tracking_metrics,
            )
            failed.append(transition["terminated"].sum())
            ended.append(done.sum())
            self.episodes.update(
                reward,
                transition["terminated"],
                transition["truncated"],
                self.env.supermimic_reward_terms,
                self.env.supermimic_tracking_metrics,
                self.env.supermimic_termination_reasons,
                remaining_steps=remaining_steps,
            )
            tracking.append(
                torch.stack([self.env.supermimic_tracking_metrics[name].mean() for name in TRACKING_METRICS])
            )
            joint_errors.append(self.env.supermimic_tracking_metrics["error_joint_pos_rms"].square().mean().sqrt())
            self.replay.append(**transition)
            self.algorithm._observe_transition(transition)
            ref, _ = self.bank.frames(self.command.motion_indices, self.command.time_steps, 1)
            self.history.push(self.obs["state"], self.obs["context"], ref[:, 0], terminated | truncated)
            rewards.append(reward.mean())
            self.sim_steps += self.env.num_envs
        errors = dict(zip(TRACKING_METRICS, torch.stack(tracking).mean(0).cpu().tolist(), strict=True))
        self.collection_metrics = dict(
            failure_fraction=torch.stack(failed).sum().item() / (steps * self.env.num_envs),
            episodes_ended=torch.stack(ended).sum().item(),
            root_position_error=errors["error_anchor_pos"],
            joint_position_rmse=torch.stack(joint_errors).mean().item(),
            **{f"motion/{name}": value for name, value in errors.items()},
            **{f"motion/{name}": value for name, value in self.command.return_sampler.metrics().items()},
            **self.episodes.metrics(),
        )
        return torch.stack(rewards).mean().item()

    def synchronize(self):
        if hasattr(self, "math") and self.math.default_q.is_cuda:
            torch.cuda.synchronize(self.math.default_q.device)

    def add_git_repo_to_log(self, path):
        from whole_body_tracking.rsl_rl.utils.utils import store_code_state

        store_code_state(str(self.directory), [path])

    def learn(self):
        started_learning = time.perf_counter()
        policy_started, policy_iterations = None, 0
        # Always refill on resume: checkpoint intentionally does not contain replay.
        self.collect(max(self.cfg.warmup_steps, self.cfg.world_window, self.cfg.history_length))
        fields = [
            "iteration",
            "sim_steps",
            "mean_reward",
            "mean_step_reward",
            "world_loss",
            "world_loss_per_step",
            "state_loss",
            "world_error_last",
            "actor_loss",
            "critic_loss",
            "critic_loss_per_step",
            "imagination_survival",
            "imagination_objective",
            "imagination_reward_mean",
            "action_abs_mean",
            "mean_noise_std",
            "actor_grad_norm",
            "phase",
            "learning_rate",
            "iteration_s",
            "collection_s",
            "learning_s",
            "world_update_s",
            "policy_update_s",
            "checkpoint_s",
            "wall_s",
            "elapsed_s",
            "eta_s",
            "env_steps_per_s",
            "failure_fraction",
            "episodes_ended",
            "mean_episode_length",
            "episode_failure_rate",
            "episode_normalized_return",
            "mean_episode_planned_length",
            "root_position_error",
            "joint_position_rmse",
            *[f"episode_reward/{name}" for name in self.math.reward_term_names],
            *[f"motion/{name}" for name in (*TRACKING_METRICS, *EPISODE_METRICS, *SAMPLING_METRICS)],
            *[f"termination/{name}" for name in TERMINATION_METRICS],
            "world_error_first",
            "world_prediction_nse_first",
            "world_prediction_nse_last",
            "world_prediction_windows",
            "world_diagnostic_s",
            "world_grad_norm",
            "critic_grad_norm",
            "critic_value_mean",
            "critic_target_mean",
            "imagination_return",
            "imagination_continuation",
            "policy_updates",
            "imagined_steps",
            "world_updates",
            "replay_transitions",
            *[f"imagination_reward/{name}" for name in self.math.reward_term_names],
            "gpu_allocated_gib",
            "gpu_peak_gib",
            *self.extra_metric_tags(),
        ]
        self.directory.joinpath("metrics_protocol.json").write_text(
            json.dumps(
                {
                    "version": 2,
                    "paper": "https://arxiv.org/pdf/2610.28480",
                    "episode_normalized_return": "undiscounted return / (entry planned steps * max step reward)",
                    "max_step_reward": self.math.max_step_reward,
                    "planned_steps": "min(reference transitions remaining, time limit remaining), frozen at entry",
                    "training_population": "recent completed episodes; adaptive reset sampling, exploration on",
                    "mean_noise_std": (
                        "mean of action-distribution standard deviations before action clipping, as in GMT-Sonic; "
                        "SuperMimic uses the same fixed action_noise for every action dimension"
                    ),
                    "world_prediction": "last collected contiguous window, before optimizer updates; terminal included",
                    "world_prediction_reduction": "mean((state error / fixed nominal scale)**2) at step 1 and k",
                    "world_prediction_window": self.cfg.world_window,
                    "world_prediction_scales": self.cfg.world_error_scales,
                    "world_prediction_scale_order": [
                        "root_pos_m",
                        "root_rot_rad",
                        "root_v_m_s",
                        "root_w_rad_s",
                        "joint_pos_rad",
                        "joint_v_rad_s",
                    ],
                    "world_prediction_scale_source": "GMT constants; paper does not disclose numerical nominal scales",
                    "world_loss": "time-summed replay loss (Eq. 1), retaining existing output-std normalization",
                    "critic_loss": "time-summed squared value error per rollout (Eq. 3)",
                    "benchmark": "full-clip evaluation is separate; training failures are not unique failed motions",
                },
                indent=2,
            )
            + "\n"
        )
        self.writer = self.make_writer()
        with self.writer, self.directory.joinpath("metrics.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            while self.iteration < self.cfg.max_iterations:
                self.synchronize()
                started = time.perf_counter()
                if self.iteration >= self.cfg.world_only_iterations and policy_started is None:
                    policy_started = started
                lr = self.algorithm.set_iteration(self.iteration)
                collection_steps = self.cfg.collection_steps(self.iteration)
                reward = self.collect(collection_steps)
                self.synchronize()
                collected = time.perf_counter()
                metrics = {}
                if (
                    self.cfg.world_diagnostic_interval
                    and (self.iteration + 1) % self.cfg.world_diagnostic_interval == 0
                ):
                    batch = self.replay.latest_windows(
                        self.cfg.world_diagnostic_envs,
                        self.cfg.world_window,
                        self.env.device,
                        env_offset=(self.iteration // self.cfg.world_diagnostic_interval)
                        * self.cfg.world_diagnostic_envs,
                    )
                    metrics.update(self.algorithm.prediction_metrics(batch))
                    self.synchronize()
                    metrics["world_diagnostic_s"] = time.perf_counter() - collected
                metrics.update(self.algorithm.fit_world(self.replay, self.bank))
                self.synchronize()
                world_done = time.perf_counter()
                phase = "world_warmup"
                if self.iteration >= self.cfg.world_only_iterations:
                    if self.cfg.compile_kernels and policy_iterations == 0:
                        print(
                            f"[SuperMimic] Starting policy update at iteration {self.iteration + 1}. "
                            "First-use Actor/Critic compilation may take several minutes; "
                            "the iteration log follows after the update completes.",
                            flush=True,
                        )
                    metrics.update(self.algorithm.improve_policy(self.replay, self.bank))
                    phase = "policy"
                    policy_iterations += 1
                self.synchronize()
                updated = time.perf_counter()
                self.iteration += 1
                save_started = time.perf_counter()
                if self.iteration % self.cfg.save_interval == 0:
                    self.save(self.directory / f"model_{self.iteration}.pt")
                checkpoint_s = time.perf_counter() - save_started
                metrics.update(getattr(self, "collection_metrics", {}))
                metrics.update(
                    iteration=self.iteration,
                    sim_steps=self.sim_steps,
                    mean_step_reward=reward,
                    # GMT-Sonic logs policy.action_std.mean(). Collection here uses
                    # the same fixed Gaussian std for every action/environment, so
                    # this is its exact analytic mean, not sampled action variance.
                    mean_noise_std=float(self.cfg.action_noise),
                    learning_rate=lr,
                    iteration_s=updated - started,
                    collection_s=collected - started,
                    learning_s=updated - collected,
                    world_update_s=world_done - collected,
                    policy_update_s=updated - world_done,
                    checkpoint_s=checkpoint_s,
                    env_steps_per_s=collection_steps * getattr(self.env, "num_envs", 0) / (updated - started),
                    phase=phase,
                    policy_updates=max(0, self.iteration - self.cfg.world_only_iterations),
                    imagined_steps=max(0, self.iteration - self.cfg.world_only_iterations)
                    * self.cfg.imagination_batch_size
                    * self.cfg.horizon,
                    world_updates=self.iteration * self.cfg.world_batches,
                    replay_transitions=len(self.replay) * self.env.num_envs,
                )
                if hasattr(self, "math") and self.math.default_q.is_cuda:
                    metrics.update(
                        gpu_allocated_gib=torch.cuda.memory_allocated() / 2**30,
                        gpu_peak_gib=torch.cuda.max_memory_allocated() / 2**30,
                    )
                metrics["wall_s"] = time.perf_counter() - started
                metrics["elapsed_s"] = time.perf_counter() - started_learning
                # Policy updates are more expensive than world-only warmup. Estimate
                # remaining time from policy iterations in this invocation only.
                if policy_iterations:
                    metrics["eta_s"] = (
                        (time.perf_counter() - policy_started)
                        / policy_iterations
                        * (self.cfg.max_iterations - self.iteration)
                    )
                writer.writerow(metrics)
                stream.flush()
                if self.iteration % self.cfg.log_interval == 0 or self.iteration == self.cfg.max_iterations:
                    self.log_metrics(metrics)
                    self.writer.flush()
                if (
                    self.cfg.motion_stats_interval
                    and hasattr(self, "motion_stats")
                    and (
                        self.motion_stats.steps // self.cfg.motion_stats_interval
                        > self.motion_stats.last_report // self.cfg.motion_stats_interval
                        or self.iteration == self.cfg.max_iterations
                    )
                ):
                    self.motion_stats.report(
                        self.command.return_sampler, self.env.step_dt, self.directory, self.iteration
                    )
        self.save(self.directory / f"model_{self.iteration}.pt")
        self.save(self.directory / "model_final.pt")
        self.directory.joinpath("exported").mkdir(exist_ok=True)
        self.export(self.directory / "exported/policy.pt")
        self.directory.joinpath("completion.json").write_text(
            json.dumps(
                dict(
                    iteration=self.iteration,
                    sim_steps=self.sim_steps,
                    learn_wall_s=time.perf_counter() - started_learning,
                ),
                indent=2,
            )
            + "\n"
        )

    def make_writer(self):
        if self.cfg.logger == "wandb":
            from whole_body_tracking.rsl_rl.utils.wandb_utils import WandbSummaryWriter

            writer = WandbSummaryWriter(log_dir=str(self.directory), flush_secs=10, cfg=self.cfg.to_dict())
        elif self.cfg.logger == "neptune":
            from whole_body_tracking.rsl_rl.utils.neptune_utils import NeptuneSummaryWriter

            writer = NeptuneSummaryWriter(log_dir=str(self.directory), flush_secs=10, cfg=self.cfg.to_dict())
        else:
            from torch.utils.tensorboard import SummaryWriter

            writer = SummaryWriter(log_dir=str(self.directory), flush_secs=10)
        return writer

    def log_metrics(self, metrics):
        tags = {
            "mean_reward": "Train/mean_reward",
            "mean_episode_length": "Train/mean_episode_length",
            "mean_step_reward": "Train/mean_step_reward",
            "episode_failure_rate": "Train/episode_failure_rate",
            "episode_normalized_return": "Train/episode_normalized_return",
            "mean_episode_planned_length": "Train/mean_episode_planned_length",
            "episodes_ended": "Train/episodes_ended",
            "world_loss": "Loss/world",
            "world_loss_per_step": "Loss/world_per_step",
            "world_error_last": f"WorldModel/train_scaled_mse_{self.cfg.world_window}step",
            "world_error_first": "WorldModel/train_scaled_mse_1step",
            "world_prediction_nse_first": "WorldModel/online_prediction_nse_1step",
            "world_prediction_nse_last": f"WorldModel/online_prediction_nse_{self.cfg.world_window}step",
            "world_prediction_windows": "WorldModel/online_prediction_valid_windows",
            "world_diagnostic_s": "Perf/world_diagnostic_time",
            "world_grad_norm": "Loss/world_grad_norm",
            "critic_grad_norm": "Loss/critic_grad_norm",
            "critic_value_mean": "Critic/value_mean",
            "critic_target_mean": "Critic/target_mean",
            "actor_loss": "Loss/actor",
            "critic_loss": "Loss/critic",
            "critic_loss_per_step": "Loss/critic_per_step",
            "learning_rate": "Loss/learning_rate",
            "actor_grad_norm": "Loss/actor_grad_norm",
            "imagination_survival": "Imagination/survival",
            "imagination_objective": "Imagination/objective",
            "imagination_reward_mean": "Imagination/mean_step_reward",
            "imagination_return": "Imagination/undiscounted_return",
            "imagination_continuation": "Imagination/continuation_mean",
            "root_position_error": "Tracking/root_position_error_m",
            "joint_position_rmse": "Tracking/joint_position_rmse_rad",
            "env_steps_per_s": "Perf/total_fps",
            "collection_s": "Perf/collection_time",
            "learning_s": "Perf/learning_time",
            "world_update_s": "Perf/world_update_time",
            "policy_update_s": "Perf/policy_update_time",
            "elapsed_s": "Perf/elapsed_time",
            "eta_s": "Perf/eta",
            "checkpoint_s": "Perf/checkpoint_time",
            "gpu_allocated_gib": "Perf/gpu_allocated_gib",
            "gpu_peak_gib": "Perf/gpu_peak_gib",
            "policy_updates": "Train/policy_updates",
            "imagined_steps": "Train/imagined_steps",
            "world_updates": "Train/world_updates",
            "replay_transitions": "Train/replay_transitions",
            "action_abs_mean": "Policy/action_abs_mean",
            "mean_noise_std": "Policy/mean_noise_std",
            **{f"episode_reward/{name}": f"Episode_Reward/{name}" for name in self.math.reward_term_names},
            **{f"imagination_reward/{name}": f"Imagination_Reward/{name}" for name in self.math.reward_term_names},
            **{
                f"motion/{name}": f"Metrics/motion/{name}"
                for name in (*TRACKING_METRICS, *EPISODE_METRICS, *SAMPLING_METRICS)
            },
            **{f"termination/{name}": f"Episode_Termination/{name}" for name in TERMINATION_METRICS},
            **self.extra_metric_tags(),
        }
        for key, tag in tags.items():
            if key in metrics:
                self.writer.add_scalar(tag, metrics[key], self.iteration)
        self.writer.add_scalar("Train/policy_phase", int(metrics["phase"] == "policy"), self.iteration)
        print(format_metrics(self.iteration, self.cfg, metrics, tags), flush=True)

    def save(self, path):
        payload = {
            "format_version": FORMAT_VERSION,
            "config": asdict(self.cfg),
            "contract": self.contract,
            "algorithm": self.algorithm.state_dict(),
            "iteration": self.iteration,
            "sim_steps": self.sim_steps,
            "sampler": self.command.return_sampler.state_dict(),
            "motion_stats": self.motion_stats.state_dict(),
            "motion_files": self.command.motion_files,
            "motion_lengths": self.command.motion_lengths.cpu(),
            "motion_velocity_modes": self.bank.velocity_modes,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if self.math.default_q.is_cuda else [],
        }
        path = Path(path)
        temporary = path.with_suffix(".tmp")
        torch.save(payload, temporary)
        temporary.replace(path)
        # Stable filenames keep one validated full/split set per training run.
        manifest = self.export_checkpoint(path)
        from whole_body_tracking.utils.rknn_export import export_checkpoint_rknn

        export_checkpoint_rknn(
            {
                Path(model["file"]).with_suffix(".rknn").name: path.parent / "exported" / model["file"]
                for model in manifest["models"].values()
            },
            path,
        )

    def export_checkpoint(self, path):
        return export_checkpoint(path)

    def load(self, path):
        checkpoint = torch.load(path, map_location=self.math.default_q.device, weights_only=True)
        validate_checkpoint(checkpoint)
        if checkpoint["config"].get("algorithm_revision") != self.cfg.algorithm_revision:
            raise ValueError(
                "SuperMimic algorithm revision mismatch; revision 4 aligns with vibed and requires a fresh run"
            )
        saved_contract = dict(checkpoint["contract"])
        if "mdp_configuration" not in saved_contract:
            from .task_config.mdp import resolve_mdp_cfg

            historical = resolve_mdp_cfg(reward_configuration=saved_contract.get("reward_configuration"))
            historical.world_error.prediction_scales = tuple(checkpoint["config"].get(
                "world_error_scales", historical.world_error.prediction_scales))
            saved_contract["mdp_configuration"] = historical.to_dict()
        # Prediction scales only label diagnostics; historically they could be
        # changed on resume. Reward scales and world-loss floors stay strict.
        if "mdp_configuration" in self.contract:
            from copy import deepcopy

            saved_contract["mdp_configuration"] = deepcopy(saved_contract["mdp_configuration"])
            saved_contract["mdp_configuration"]["world_error"]["prediction_scales"] = (
                self.math.mdp_cfg.to_dict()["world_error"]["prediction_scales"]
            )
        validate_contract(self.contract, saved_contract)
        # Architecture and optimization settings must not silently change on resume.
        actual, saved = asdict(self.cfg), checkpoint["config"]
        for key in actual.keys() - {
            "max_iterations",
            "save_interval",
            "replay_device",
            "compile_kernels",
            "compile_backend",
            "amp_dtype",
            "experiment_name",
            "run_name",
            "logger",
            "wandb_project",
            "neptune_project",
            "device",
            "resume",
            "load_run",
            "load_checkpoint",
            "log_interval",
            "motion_stats_interval",
            "episode_buffer_size",
            "world_diagnostic_interval",
            "world_diagnostic_envs",
            "world_error_scales",
        }:
            if actual[key] != saved[key]:
                raise ValueError(f"Resume configuration mismatch: {key}")
        if self.command.motion_files != checkpoint["motion_files"] or not torch.equal(
            self.command.motion_lengths.cpu(), checkpoint["motion_lengths"].cpu()
        ):
            raise ValueError("Resume motion library differs; reset-sampler statistics would refer to different bins")
        if self.bank.velocity_modes != checkpoint["motion_velocity_modes"]:
            raise ValueError("Resume motion velocity conventions differ")
        self.algorithm.load_state_dict(checkpoint["algorithm"])
        self.command.return_sampler.load_state_dict(checkpoint["sampler"])
        if "motion_stats" in checkpoint:
            self.motion_stats.load_state_dict(checkpoint["motion_stats"])
        self.iteration, self.sim_steps = checkpoint["iteration"], checkpoint["sim_steps"]
        torch.set_rng_state(checkpoint["torch_rng"].cpu())
        if self.math.default_q.is_cuda and checkpoint["cuda_rng"]:
            torch.cuda.set_rng_state_all([value.cpu() for value in checkpoint["cuda_rng"]])
        # Replay/simulator state is deliberately recollected; this is not a bitwise restart.
        self.obs = None
        self.history.value = None

    def export(self, path):
        # The deployed actor takes only noisy proprioception history and a motion goal.
        # No world model, sim context or privileged critic is part of this graph.
        actor = type(self.algorithm.actor)(self.math, self.cfg).to(self.math.default_q.device)
        actor.load_state_dict(self.algorithm.actor.state_dict())
        actor.amp = "none"  # Portable TorchScript export; do not bake CUDA autocast into it.
        actor.eval()
        history = self.math.default_q.new_zeros(1, self.cfg.history_length, self.math.layout.observation_dim)
        goal = self.math.default_q.new_zeros(1, self.cfg.future_frames * self.math.layout.goal_frame_dim)
        with torch.no_grad():
            torch.jit.trace(actor, (history, goal)).save(str(path))
        metadata = dict(
            self.contract,
            default_q=self.math.default_q[: self.math.layout.action_dim].tolist(),
            history_length=self.cfg.history_length,
            future_frames=self.cfg.future_frames,
            observation_noise=self.math.obs_noise.tolist(),
        )
        Path(path).with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
