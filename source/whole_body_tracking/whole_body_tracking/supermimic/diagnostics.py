"""Compact console output and per-motion diagnostics from pre-reset transitions."""

import csv
import os
from datetime import timedelta
from pathlib import Path

import torch

from .metrics import EPISODE_METRICS, SAMPLING_METRICS, TRACKING_METRICS


def format_metrics(iteration, cfg, metrics, tags):
    width = 120
    lines = ["#" * width, f" Learning iteration {iteration}/{cfg.max_iterations} ".center(width)]

    def cells(items):
        for start in range(0, len(items), 3):
            lines.append("  " + " | ".join(f"{text:<37}" for text in items[start : start + 3]).rstrip())

    def group(label, keys):
        values = [(key, metrics[key]) for key in keys if key in metrics]
        if values:
            lines.append(f"[{label}]")
            cells([f"{tags[key].rsplit('/', 1)[-1]}: {value:.5g}" for key, value in values])

    phase = metrics["phase"]
    if phase == "world_warmup":
        phase += f" (actor/critic start at {cfg.world_only_iterations + 1})"
    lines.append(f"Phase: {phase}")
    perf = [f"Computation: {metrics['env_steps_per_s']:.0f} steps/s"]
    perf.extend(
        f"{label}: {metrics[key]:.3f}s"
        for key, label in (
            ("collection_s", "Collection"),
            ("learning_s", "Learning"),
        )
        if key in metrics
    )
    cells(perf)
    policy = []
    if "mean_action_std" in metrics:
        policy.append(f"Mean action std: {metrics['mean_action_std']:.6g}")
    if "learning_rate" in metrics:
        policy.append(f"Learning rate: {metrics['learning_rate']:.6g}")
    cells(policy)
    summary = [
        ("mean_reward", "Mean reward"),
        ("mean_episode_length", "Mean episode length"),
        ("mean_step_reward", "Mean step reward"),
    ]
    cells([f"{label}: {metrics[key]:.6g}" for key, label in summary if key in metrics])
    if "mean_reward" not in metrics:
        lines.append("Episode statistics: waiting for the first completed episode")
    group("Loss", ["world_loss", "actor_loss", "critic_loss", "world_grad_norm", "actor_grad_norm",
                   "critic_grad_norm", "perception_grad_norm"])
    group(
        "WorldModel",
        [
            "world_error_first",
            "world_error_last",
            "world_loss_per_valid_step",
            "world_valid_step_fraction",
            "world_valid_first_windows",
            "world_valid_last_windows",
            "world_prediction_nse_first",
            "world_prediction_nse_last",
            "world_prediction_windows",
        ],
    )
    group("Episode_Reward", [key for key in tags if key.startswith("episode_reward/")])
    group("Train", ["episode_failure_rate", "episodes_ended", "episode_normalized_return",
                    "mean_episode_planned_length", "physics_invalid_steps"])
    group("Recovery", ["motion/mpjpe_recovery", "recovery_survival_time", "recovery_steps", "recovery_episodes_ended"])
    group("Tracking", ["anchor_position_error", "joint_position_rmse", "tracking_valid_samples", "tracking_valid_fraction"])
    group("Critic", ["critic_value_mean", "critic_target_mean"])
    group("Policy", ["action_abs_mean"])
    group("Perception", [key for key, tag in tags.items() if tag.startswith("Perception/")])
    group("Terrain", [key for key, tag in tags.items() if tag.startswith("Terrain/")])
    group(
        "Imagination",
        [
            "imagination_survival",
            "imagination_objective",
            "imagination_reward_mean",
            "imagination_return",
            "imagination_continuation",
            "imagination_known_fraction",
            "imagination_action_abs_mean",
        ],
    )
    group("Imagination_Reward", [key for key in tags if key.startswith("imagination_reward/")])
    group("Metrics/motion", [f"motion/{name}" for name in TRACKING_METRICS])
    group("Metrics/motion episode", [f"motion/{name}" for name in EPISODE_METRICS])
    group("Metrics/motion sampling", [f"motion/{name}" for name in SAMPLING_METRICS])
    group("Episode_Termination", [key for key in tags if key.startswith("termination/")])
    lines.append("-" * width)
    cells(
        ([f"Total timesteps: {metrics['sim_steps']}"] if "sim_steps" in metrics else [])
        + ([f"Iteration time: {metrics['iteration_s']:.3f}s"] if "iteration_s" in metrics else [])
    )
    elapsed = str(timedelta(seconds=int(metrics.get("elapsed_s", 0))))
    eta = str(timedelta(seconds=int(metrics["eta_s"]))) if "eta_s" in metrics else "pending policy phase"
    cells([f"Time elapsed: {elapsed}", f"ETA: {eta}"])
    return "\n".join(lines)


class MotionStatistics:
    """Report-window tracking means and completed episodes, smoothed with EMA 0.2.

    All steps, including terminal physics states, use the pre-reset motion ID.
    The three tracking columns share physics-valid steps where all three error
    fields are finite; raw steps and completed episodes still include failures.
    Only aggregates are copied to CPU at table time. These statistics do not
    change the sampler or the optimization objective.
    """

    def __init__(self, motion_files, num_envs, device):
        self.files = [str(path) for path in motion_files]
        self.pending = torch.zeros(len(self.files), 7, device=device)
        self.total = torch.zeros_like(self.pending)
        self.pending_valid_steps = torch.zeros(len(self.files), device=device)
        self.total_valid_steps = torch.zeros_like(self.pending_valid_steps)
        # body position, root XY, joint RMS, failure fraction, episode length
        self.mean = torch.zeros(len(self.files), 5, device=device)
        self.episode_lengths = torch.zeros(num_envs, device=device)
        self.steps = 0
        self.last_report = 0

    @torch.no_grad()
    def update(self, motion, terminated, truncated, tracking, *, physics_valid=None):
        self.episode_lengths += 1
        done = (terminated | truncated).float()
        errors = torch.stack((tracking["error_body_pos"], tracking["error_anchor_xy"],
                              tracking["error_joint_pos_rms"]), dim=1)
        valid = torch.isfinite(errors).all(-1)
        if physics_valid is not None:
            valid &= physics_valid
        errors = torch.where(valid[:, None], errors, 0.0)
        values = torch.stack(
            (
                torch.ones_like(done),
                errors[:, 0],
                errors[:, 1],
                errors[:, 2],
                done,
                terminated.float(),
                self.episode_lengths * done,
            ),
            dim=1,
        )
        self.pending.index_add_(0, motion, values)
        self.pending_valid_steps.index_add_(0, motion, valid.float())
        self.episode_lengths *= 1 - done
        self.steps += 1

    @torch.no_grad()
    def snapshot(self, sampler, dt):
        counts = torch.cat((self.pending_valid_steps[:, None].expand(-1, 3), self.pending[:, [4, 4]]), dim=1)
        previous = torch.cat((self.total_valid_steps[:, None].expand(-1, 3), self.total[:, [4, 4]]), dim=1)
        current = self.pending[:, [1, 2, 3, 5, 6]] / counts.clamp_min(1)
        updated = torch.where(previous > 0, self.mean.lerp(current, 0.2), current)
        self.mean.copy_(torch.where(counts > 0, updated, self.mean))
        self.total += self.pending
        self.total_valid_steps += self.pending_valid_steps
        self.pending.zero_()
        self.pending_valid_steps.zero_()
        probability = torch.zeros_like(sampler.lengths, dtype=torch.float32)
        probability.scatter_add_(0, sampler.motion_ids, sampler.probabilities())
        values = (
            torch.cat(
                (self.mean, self.total[:, [0, 4]], probability[:, None], ((sampler.lengths - 1) * dt)[:, None],
                 self.total_valid_steps[:, None]), dim=1
            )
            .cpu()
            .tolist()
        )
        root = Path(os.path.commonpath([str(Path(path).resolve().parent) for path in self.files]))
        rows = []
        for path, (body, anchor, joint, failure, length, steps, episodes, prob, duration, valid_steps) in zip(
            self.files, values, strict=True
        ):
            if not steps:
                continue  # Never rank unobserved motions as perfect or failed.
            rows.append(
                dict(
                    file=str(Path(path).resolve().relative_to(root)),
                    path=path,
                    mpjpe_mm=body * 1000 if valid_steps else None,
                    root_xy_m=anchor if valid_steps else None,
                    joint_rmse_rad=joint if valid_steps else None,
                    failure_rate=failure if episodes else None,
                    episode_s=length * dt if episodes else None,
                    duration_s=duration,
                    sampling_probability=prob,
                    observed_steps=int(steps),
                    valid_tracking_steps=int(valid_steps),
                    completed_episodes=int(episodes),
                )
            )
        rows.sort(key=lambda row: (row["mpjpe_mm"] is None, -(row["mpjpe_mm"] or 0),
                                   -(row["root_xy_m"] or 0), row["file"]))
        self.last_report = self.steps
        return rows

    def report(self, sampler, dt, directory, iteration):
        rows = self.snapshot(sampler, dt)
        destination = Path(directory) / "motion_stats.csv"
        if rows:
            temporary = destination.with_suffix(".csv.tmp")
            with temporary.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            temporary.replace(destination)
        selected = rows[:100]
        width = max([4, *(len(row["file"]) for row in selected)])
        lines = [
            f"[MotionStats @ step {self.steps}, iteration {iteration}] Worst {len(selected)} / "
            f"{len(rows)} observed motions; sort: MPJPE descending; report-window EMA=0.2",
            f"{'#':>3}  {'File':<{width}}  {'Dur(s)':>7} {'MPJPE(mm)':>10} {'RootXY(m)':>10} "
            f"{'Q_RMS(rad)':>10} {'Fail':>7} {'Ep(s)':>7} {'Prob':>8} {'Episodes':>8}",
        ]
        lines.append("-" * len(lines[-1]))
        for index, row in enumerate(selected, 1):
            failure = "-" if row["failure_rate"] is None else f"{row['failure_rate']:.1%}"
            duration = "-" if row["episode_s"] is None else f"{row['episode_s']:.2f}"
            body = "-" if row["mpjpe_mm"] is None else f"{row['mpjpe_mm']:.2f}"
            anchor = "-" if row["root_xy_m"] is None else f"{row['root_xy_m']:.3f}"
            joint = "-" if row["joint_rmse_rad"] is None else f"{row['joint_rmse_rad']:.3f}"
            lines.append(
                f"{index:>3}  {row['file']:<{width}}  {row['duration_s']:7.1f} {body:>10} "
                f"{anchor:>10} {joint:>10} {failure:>7} {duration:>7} "
                f"{row['sampling_probability']:8.3%} {row['completed_episodes']:8d}"
            )
        lines.append(f"All observed motions: {destination}")
        print("\n".join(lines), flush=True)

    def state_dict(self):
        return {name: getattr(self, name) for name in (
            "pending", "total", "mean", "steps", "last_report", "pending_valid_steps", "total_valid_steps")}

    def load_state_dict(self, state):
        for name in ("pending", "total", "mean"):
            getattr(self, name).copy_(state[name])
        # Historical reports did not retain a validity mask. Their original
        # denominators remain raw steps; new observations use valid-only counts.
        self.pending_valid_steps.copy_(state.get("pending_valid_steps", state["pending"][:, 0]))
        self.total_valid_steps.copy_(state.get("total_valid_steps", state["total"][:, 0]))
        self.steps, self.last_report = state["steps"], state["last_report"]
        # Simulator episodes are reset on resume; aggregate history is retained.
        self.episode_lengths.zero_()
