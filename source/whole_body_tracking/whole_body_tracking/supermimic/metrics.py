"""Training diagnostics and convergence checks; no optimization side effects."""

import math
import statistics


class ActionStatistics:
    """Per-joint population std over raw actor outputs in one collection window.

    Merge batch moments to include variation across both environments and time
    without keeping every warmup action in GPU memory. Joint means remain
    separate: differences between joints are not variation of a joint's output.
    """

    def __init__(self):
        self.count = 0
        self.mean = None
        self.m2 = None
        self.abs_sum = None

    def update(self, actions):
        import torch

        actions = actions.detach().float()
        if actions.ndim != 2 or actions.shape[1] == 0:
            raise ValueError("Action statistics require a nonempty action dimension: [samples, actions]")
        count = actions.shape[0]
        if count == 0:
            return
        variance, mean = torch.var_mean(actions, dim=0, correction=0)
        m2 = variance * count
        if self.count == 0:
            self.mean, self.m2 = mean, m2
            self.abs_sum = actions.abs().sum()
        else:
            if mean.shape != self.mean.shape:
                raise ValueError("Action dimension changed within the collection window")
            total = self.count + count
            delta = mean - self.mean
            self.m2 += m2 + delta.square() * (self.count * count / total)
            self.mean += delta * (count / total)
            self.abs_sum += actions.abs().sum()
        self.count += count

    def mean_std(self):
        if not self.count:
            raise ValueError("Cannot report action std before collecting actions")
        return (self.m2 / self.count).clamp_min(0).sqrt().mean().item()

    def mean_abs(self):
        if not self.count:
            raise ValueError("Cannot report action magnitude before collecting actions")
        return (self.abs_sum / (self.count * self.mean.numel())).item()


TRACKING_METRICS = (
    "error_anchor_pos", "error_anchor_xy", "error_anchor_rot", "error_anchor_lin_vel", "error_anchor_ang_vel",
    "error_body_pos", "error_body_rot", "error_body_pos_global", "error_body_rot_global",
    "error_body_lin_vel", "error_body_ang_vel", "error_joint_pos", "error_joint_vel",
    "error_joint_pos_rms", "error_joint_vel_rms", "mpjpe",
)
EPISODE_METRICS = {
    "ep_error_anchor_xy": "error_anchor_xy",
    "ep_error_anchor_rot": "error_anchor_rot",
    "ep_error_body_pos": "error_body_pos",
    "ep_error_body_rot": "error_body_rot",
    "ep_error_joint_pos_rms": "error_joint_pos_rms",
}
TERMINATION_METRICS = ("time_out", "clip_end", "fallen", "root_height", "root_tilt", "external_reset", "out_of_terrain")
SAMPLING_METRICS = (
    "sampling_entropy", "sampling_top1_prob", "sampling_top1_bin", "motion_sampling_prob_entropy",
    "sampling_visited_fraction", "sampling_return_mean", "sampling_return_min", "sampling_return_max",
    "sampling_eligible_bin_fraction", "sampling_remaining_steps_mean", "sampling_short_tail_prob",
    "sampling_motion_max_prob", "sampling_progress", "sampling_reliable_motion_fraction",
    "sampling_tracking_error_mean", "sampling_tracking_error_max", "sampling_survival_ema_visited_mean",
    "sampling_hard_bin_fraction", "sampling_safety_nonfinite_statistics",
    "sampling_safety_nonfinite_returns", "sampling_safety_return_clamps",
    "sampling_safety_history_repairs", "sampling_safety_logit_clamped_bins",
)


class TrackingStatistics:
    """Pool valid transitions across environments and collection time steps.

    Physical-error scalars are sample means. The separate joint RMSE pools
    squared per-sample joint RMS before taking the square root. Invalid physics
    placeholders are missing observations, never zero-error observations.
    """

    def __init__(self):
        self.total = 0
        self.sums = None

    def update(self, tracking, physics_valid=None):
        import torch

        values = torch.stack([tracking[name].detach().float() for name in TRACKING_METRICS], -1)
        valid = values.isfinite().all(-1)
        if physics_valid is not None:
            valid &= physics_valid
        values = torch.where(valid[:, None], values, 0.0)
        joint = values[:, TRACKING_METRICS.index("error_joint_pos_rms")]
        sums = torch.cat((values.sum(0), joint.square().sum()[None], valid.sum()[None]))
        if self.sums is None:
            self.sums = sums
        else:
            self.sums += sums
        self.total += values.shape[0]

    def metrics(self):
        if self.sums is None:
            return {"tracking_valid_samples": 0, "tracking_valid_fraction": 0.0}
        *sums, squared_joint_sum, count = self.sums.cpu().tolist()
        metrics = {"tracking_valid_samples": int(count), "tracking_valid_fraction": count / self.total}
        if count:
            errors = dict(zip(TRACKING_METRICS, (value / count for value in sums), strict=True))
            metrics.update(
                anchor_position_error=errors["error_anchor_pos"],
                joint_position_rmse=math.sqrt(max(0.0, squared_joint_sum / count)),
                **{f"motion/{name}": value for name, value in errors.items()},
            )
        return metrics


def metric_tags(world_window, reward_terms, extra_tags=None):
    """One tag mapping shared by online writers and offline CSV conversion."""
    tags = {
        "mean_reward": "Train/mean_reward",
        "mean_episode_length": "Train/mean_episode_length",
        "mean_step_reward": "Train/mean_step_reward",
        "episode_failure_rate": "Train/episode_failure_rate",
        "episode_normalized_return": "Train/episode_normalized_return",
        "mean_episode_planned_length": "Train/mean_episode_planned_length",
        "episodes_ended": "Train/episodes_ended",
        "failure_fraction": "Collect/terminated_transition_fraction",
        "world_loss": "Loss/world",
        "world_loss_per_step": "Loss/world_per_step",
        "world_loss_per_valid_step": "WorldModel/train_scaled_mse_valid_steps",
        "world_valid_step_fraction": "WorldModel/train_valid_step_fraction",
        "world_valid_first_windows": "WorldModel/train_valid_first_windows",
        "world_valid_last_windows": "WorldModel/train_valid_last_windows",
        "world_error_last": f"WorldModel/train_scaled_mse_{world_window}step",
        "world_error_first": "WorldModel/train_scaled_mse_1step",
        "world_prediction_nse_first": "WorldModel/online_prediction_nse_1step",
        "world_prediction_nse_last": f"WorldModel/online_prediction_nse_{world_window}step",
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
        "imagination_return": "Imagination/survival_weighted_undiscounted_return",
        "imagination_action_abs_mean": "Imagination/action_abs_mean",
        "imagination_continuation": "Imagination/continuation_mean",
        "anchor_position_error": "Tracking/anchor_position_error_m",
        "tracking_valid_samples": "Tracking/valid_samples",
        "tracking_valid_fraction": "Tracking/valid_fraction",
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
        "mean_action_std": "Policy/mean_action_std",
        **{f"episode_reward/{name}": f"Episode_Reward/{name}" for name in reward_terms},
        **{f"imagination_reward/{name}": f"Imagination_Reward/{name}" for name in reward_terms},
        **{
            f"motion/{name}": f"Metrics/motion/{name}"
            for name in (*TRACKING_METRICS, *EPISODE_METRICS, *SAMPLING_METRICS)
        },
        **{f"termination/{name}": f"Episode_Termination/{name}" for name in TERMINATION_METRICS},
        **(extra_tags or {}),
    }
    return tags


# Persist these definitions with every run. Windows deliberately differ: an
# optimization objective, a transition error and an episode return are not
# interchangeable measures of policy quality.
METRIC_DEFINITIONS = {
    "Policy/*": {
        "population": "raw actor outputs in current collection, all environments x control steps",
        "mean_action_std": "mean over joints of population std over environment/time samples (correction=0)",
        "action_abs_mean": "mean absolute raw output over all samples and joints",
        "units": "dimensionless action, before exploration noise, clipping or PD target scaling",
        "limitation": "depends on references and visited states; neither exploration sigma nor temporal jitter",
    },
    "Train/mean_reward, Train/mean_episode_length, Episode_Reward/*": {
        "population": "last episode_window completed episodes (default 100) (or all completed if fewer), equal episode weight",
        "reward": "undiscounted sum of weighted, dt-scaled step rewards; terms sum to mean_reward",
        "length_units": "control steps",
        "comparison": "Sonic RewardManager divides episodic term sums by max_episode_length_s; this task does not",
    },
    "Train/episode_normalized_return": {
        "reduction": "mean of each completed episode's return / (max_step_reward * entry planned steps)",
        "population": "same last episode_window completed episodes (default 100); planned horizon frozen before early termination",
        "limitation": "adaptive sampled starting states and lengths; not fixed full-clip evaluation; may be negative",
    },
    "Train/mean_step_reward": {
        "population": "all environment x control steps in current collection, including terminal steps",
        "reduction": "arithmetic mean, no episode normalization",
    },
    "Train/episode_failure_rate, Episode_Termination/*": {
        "population": "same last episode_window completed episodes (default 100), equal episode weight",
        "failure": "terminated flag at episode end (not failures divided by transitions)",
        "causes": "nonexclusive flags: fallen includes root_height/root_tilt/invalid physics; flags need not sum to 1",
    },
    "Train/episodes_ended, Collect/terminated_transition_fraction": {
        "population": "current collection only",
        "ended": "number of terminated OR truncated transitions",
        "terminated_fraction": "number of terminated transitions / all environment x control transitions",
    },
    "Metrics/motion/error_*, Metrics/motion/mpjpe, Tracking/*": {
        "population": "current collection transitions with valid physics and finite tracking scalars",
        "reduction": "mean of per-transition errors; root/anchor/body positions in m, rotations in rad",
        "anchor": "configured tracking anchor, torso_Link for GMT; not necessarily pelvis root",
        "body": "body_pos/body_rot use anchor-relative alignment; *_global retain global displacement",
        "joint": "error_joint_pos/vel are active-joint L2 norms; *_rms are means of per-transition joint RMS",
        "joint_position_rmse_rad": "sqrt(mean squared active-joint errors over ALL valid transitions and joints)",
        "mpjpe": "error_body_pos * 1000, millimeters",
        "invalid": "zero placeholders excluded; missing error fields when no valid samples, coverage still logged",
        "comparison": "Sonic same-name metrics use reset-time samples/reset-batch reductions, not this population",
    },
    "Metrics/motion/ep_error_*": {
        "population": "same last episode_window completed episodes (default 100); equal weight for episodes with valid error observations",
        "reduction": "mean of each episode's finite, physics-valid per-step scalar errors",
        "invalid": "entirely invalid episodes advance window but supply no error; omit if window has none",
    },
    "WorldModel/train_scaled_mse_*step": {
        "population": "valid endpoint windows pooled across replay world batches in current iteration",
        "reduction": "mean((state-delta error / maximum(learned output std, configured error floor))**2) over state features",
        "invalid": "weighted by endpoint counts; omit endpoint with zero valid windows",
        "limitation": "normalizer and replay population evolve; not directly a fixed physical error scale",
    },
    "Loss/world, Loss/world_per_step, WorldModel/train_scaled_mse_valid_steps": {
        "world": "mean over optimizer batches of time-summed masked error divided by batch size",
        "world_per_step": "world / nominal world_window (invalid slots contribute zero)",
        "valid_steps": "sum error across batches / total VALID prediction steps",
        "coverage": "train_valid_step_fraction and endpoint counts identify denominator changes",
    },
    "WorldModel/online_prediction_nse_*": {
        "population": "latest collected contiguous windows, before world optimizer update, terminal included",
        "reduction": "state prediction MSE normalized by fixed nominal physical scales, valid endpoint means",
        "limitation": "fixed error scale, but adaptive online population; not Nash-Sutcliffe efficiency or held-out loss",
    },
    "Loss/actor, Imagination/objective": {
        "reduction": "opposite signs of same discounted survival-weighted reward plus terminal critic bootstrap",
        "limitation": "learned world and critic objective; improving it does not establish better real control",
    },
    "Imagination/mean_step_reward, Imagination_Reward/*": {
        "population": "current imagined H x batch; inactive reference slots are zero, denominator remains H x batch",
        "reduction": "weighted step reward means, without survival or discount weighting; terms sum to mean",
    },
    "Imagination/survival, Imagination/continuation_mean": {
        "survival": "mean product of all H soft continuation values",
        "continuation": "mean per-step soft continuation including inactive zero slots",
        "limitation": "soft model rollout predictions, not measured episode success rates",
    },
    "Imagination/survival_weighted_undiscounted_return, Imagination/action_abs_mean": {
        "return": "mean sum of reward_t * product of continuation before t; no discount or terminal bootstrap",
        "actions": "absolute mean of raw imagined actor actions over H x batch x joints",
    },
    "Loss/critic, Loss/critic_per_step, Critic/*": {
        "loss": "sum squared TD-lambda target errors over critic minibatches / (critic_epochs * rollout batch size)",
        "per_step": "sum squared errors / total valid transitions across optimizer epochs; equals loss / H only if all H x batch valid",
        "means": "value and target share pre-optimizer weights, updated input normalizer and valid mask",
    },
    "Loss/*grad_norm": {
        "reduction": "mean pre-clipping L2 gradient norm over corresponding optimizer updates",
    },
    "Metrics/motion/sampling_*": {
        "population": "sampler current probabilities and stored online EMA statistics, not evaluation rollouts",
        "entropy": "normalized global motion x bin entropy; unlike Sonic mean conditional-bin entropy",
        "top1_bin": "flattened maximum-probability bin index / total flattened bin count",
        "visited_fraction": "eligible start bins visited by completed episodes, not fraction of traversed frames",
        "return": "start-bin EMAs of bounded discounted bootstrapped normalized returns; diagnostics only in GMT hierarchy",
        "survival": "mean survival EMA over updated motions; initialization bias remains; not measured episode failure rate",
        "tracking_error": "reliable-motion EMA mean/max; missing when no motion has enough tracking observations",
    },
    "motion_stats.csv": {
        "window": "report-window samples smoothed with EMA 0.2; not last 100 episodes",
        "tracking": "finite physics-valid frames only; valid_tracking_steps separate from raw observed_steps",
        "root_xy_m": "historical column name: configured anchor XY error (torso for GMT)",
        "joint_rmse_rad": "historical column name: EMA mean of per-frame active-joint RMS, not pooled RMS",
        "legacy_resume": "imported history without valid counters retains its original raw-step denominator",
    },
    "Train/recovery_*, Metrics/motion/mpjpe_recovery, Train/physics_invalid_steps": {
        "population": "current collection only, not the rolling completed-episode window",
        "mpjpe": "mean valid recovery transition body-position error, mm",
        "survival_time": "mean episode duration in seconds for recovery episodes ending in this collection",
        "sample_count": "valid recovery transitions, not number of episodes",
        "physics_invalid_steps": "invalid physics environment-transitions in this collection",
    },
    "Perception/*": {
        "height_mse": "mean per-optimizer-batch supervised map MSE objective",
        "height_rmse_m": "sqrt(MSE pooled by supervised cell weight); missing when no supervised cells",
        "known_fraction": "mean sensor known mask over map cells, not prediction accuracy",
    },
    "Terrain/*": {
        "reference_ik_error_m": "maximum IK position residual of last reference-adaptation call in policy update",
        "reference_foot_clearance_m": "minimum foot clearance of that adaptation, not physical foot contact rate",
        "level_mean": "mean terrain level over environments at collection end",
    },
    "Perf/*": {
        "total_fps": "collected transitions / (collection + learning time), excludes checkpoint/export/log writes",
        "gpu_peak_gib": "CUDA maximum allocated memory since process allocator peak reset, not current allocated memory",
        "world_update_time": "includes optional online world_diagnostic_time; do not add them twice",
    },
}


def assess_convergence(evaluations, rewards, protocol, world_only_iterations=500):
    """Require fixed full-library evaluations and consecutive complete reward windows.

    ``rewards`` maps iteration number to collected raw per-control-step reward.
    A plateau is not a statement that the policy tracks accurately.
    """
    ordered = sorted(evaluations, key=lambda row: row["iteration"])
    if len({row["iteration"] for row in ordered}) != len(ordered):
        raise ValueError("Duplicate evaluated iterations")
    iteration = ordered[-1]["iteration"] if ordered else 0
    checks = {"minimum_policy_updates": iteration - world_only_iterations >= protocol["min_policy_updates"]}
    count = protocol["evaluation_stable_intervals"] + 1
    recent = ordered[-count:]
    checks["enough_evaluations"] = len(recent) == count
    returns = [row["mean_normalized_return"] for row in recent]
    success = [row["success_rate"] for row in recent]
    if any(not math.isfinite(value) for value in returns + success):
        raise ValueError("Nonfinite evaluation metric")
    gaps = [b["iteration"] - a["iteration"] for a, b in zip(recent, recent[1:], strict=False)]
    checks["fixed_evaluation_intervals"] = len(gaps) == count - 1 and all(
        gap == protocol["evaluation_interval_iterations"] for gap in gaps
    )
    return_span = max(returns) - min(returns) if returns else None
    success_span = max(success) - min(success) if success else None
    # A small per-interval change can hide persistent drift. Require the entire
    # plateau window to fit inside the declared tolerance too.
    checks["evaluation_return_stable"] = (
        checks["enough_evaluations"] and return_span <= protocol["evaluation_return_absolute_change_max"]
    )
    checks["evaluation_success_stable"] = (
        checks["enough_evaluations"] and success_span <= protocol["success_rate_absolute_change_max"]
    )
    width = protocol["training_window_iterations"]
    ids = list(range(iteration - 2 * width + 1, iteration + 1))
    checks["complete_training_windows"] = ids[0] > world_only_iterations and all(i in rewards for i in ids)
    means, relative_change = [], None
    if checks["complete_training_windows"]:
        values = [rewards[i] for i in ids]
        if any(not math.isfinite(value) for value in values):
            raise ValueError("Nonfinite training reward")
        means = [statistics.mean(values[:width]), statistics.mean(values[width:])]
        relative_change = abs(means[1] - means[0]) / max(abs(means[0]), 1e-9)
    checks["training_reward_stable"] = (
        relative_change is not None and relative_change <= protocol["training_mean_relative_change_max"]
    )
    return dict(
        iteration=iteration,
        plateau=all(checks.values()),
        checks=checks,
        evaluation_return_span=return_span,
        evaluation_success_span=success_span,
        training_window_means=means,
        training_relative_change=relative_change,
        quality_reference_met=bool(returns) and returns[-1] >= protocol["quality_reference_return"],
        note="Statistical plateau only; deployment quality and final completion require separate review.",
    )
