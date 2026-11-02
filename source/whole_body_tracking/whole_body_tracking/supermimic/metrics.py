"""Diagnostic names and pure-Python convergence checks; no training side effects."""

import math
import statistics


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
    "sampling_tracking_error_mean", "sampling_tracking_error_max", "sampling_survival_ratio",
    "sampling_hard_bin_fraction", "sampling_safety_nonfinite_statistics",
    "sampling_safety_nonfinite_returns", "sampling_safety_return_clamps",
    "sampling_safety_history_repairs", "sampling_safety_logit_clamped_bins",
)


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
