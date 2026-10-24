"""Evidence-based plateau checks, independent of simulator and tensor runtimes."""

import math
import statistics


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
