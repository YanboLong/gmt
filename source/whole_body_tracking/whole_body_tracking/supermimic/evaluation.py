"""Complete-clip evaluation. No adaptive sampling, learning, or repeated-clip counting."""

import csv
import json
import math
import time
from pathlib import Path

import torch

from .protocol import actor_goal
from .runner import PolicyHistory


class ClipResults:
    """Track only the first episode in each slot, using pre-reset transitions."""

    def __init__(self, motion_ids, lengths, files, dt, max_step_reward=None):
        self.ids = list(motion_ids)
        self.lengths = [int(lengths[i]) for i in self.ids]
        self.files, self.dt = files, dt
        self.max_step_reward = 5 * dt if max_step_reward is None else max_step_reward
        self.steps = [0] * len(self.ids)
        self.returns = [0.0] * len(self.ids)
        self.results = [None] * len(self.ids)

    @property
    def complete(self):
        return all(result is not None for result in self.results)

    def update(self, transition):
        values = {
            key: transition[key][: len(self.ids)].detach().cpu().tolist()
            for key in ("motion", "frame", "reward", "terminated", "truncated")
        }
        for slot, motion in enumerate(self.ids):
            if self.results[slot] is not None:
                continue  # automatic resets in finished slots never count as new attempts
            frame = values["frame"][slot]
            if values["motion"][slot] != motion or frame != self.steps[slot]:
                raise RuntimeError(f"Evaluation skipped/repeated a frame in motion {motion}: {frame}")
            self.steps[slot] += 1
            if not math.isfinite(values["reward"][slot]):
                raise FloatingPointError(f"Nonfinite evaluation reward in motion {motion} at frame {frame}")
            self.returns[slot] += values["reward"][slot]
            failed = bool(values["terminated"][slot])
            clip_end = self.steps[slot] == self.lengths[slot] - 1
            if values["truncated"][slot] and not clip_end and not failed:
                raise RuntimeError("Unexpected evaluation truncation before the last reference frame")
            if failed or clip_end:
                self.results[slot] = dict(
                    motion_id=motion,
                    motion_file=self.files[motion],
                    frames=self.lengths[slot],
                    steps=self.steps[slot],
                    duration_s=self.steps[slot] * self.dt,
                    completed=clip_end and not failed,
                    failed=failed,
                    failure_frame=self.steps[slot] if failed else None,
                    return_sum=self.returns[slot],
                    # Missing steps after a fall earn zero; never normalize by survival time.
                    normalized_return=self.returns[slot] / (self.max_step_reward * (self.lengths[slot] - 1)),
                )


@torch.no_grad()
def evaluate_clips(env, actor, cfg, *, bucket_by_length=False):
    command = env.command_manager.get_term("motion")
    if not command.cfg.evaluation or not command.cfg.play_mode:
        raise ValueError("Complete-clip evaluation requires evaluation_mode()")
    actor.eval()
    lengths = command.motion_lengths.cpu().tolist()
    results = []
    order = list(range(command.num_motions))
    if bucket_by_length:
        # Keep long clips together so completed short slots do not dominate
        # simulator work. Every clip is still run once from its first frame.
        order.sort(key=lambda motion: lengths[motion], reverse=True)
    started = time.perf_counter()
    for start in range(0, command.num_motions, env.num_envs):
        ids = order[start : start + env.num_envs]
        # Pad the final batch without counting its extra slots.
        assignment = ids + [ids[-1]] * (env.num_envs - len(ids))
        command.evaluation_motion_ids.copy_(torch.tensor(assignment, device=env.device))
        tracker = ClipResults(ids, lengths, command.motion_files, env.step_dt, env.supermimic_math.max_step_reward)
        history = PolicyHistory(env.supermimic_math, cfg.history_length, noisy=False)
        obs, _ = env.reset()
        reference, _ = command.reference_bank.frames(command.motion_indices, command.time_steps, 1)
        history.push(obs["state"], obs["context"], reference[:, 0])
        for step in range(max(lengths[i] - 1 for i in ids)):
            ref, _ = command.reference_bank.frames(command.motion_indices, command.time_steps, cfg.future_frames + 1)
            action = actor(history.value, actor_goal(env.supermimic_math, obs["state"], ref))
            obs, _, terminated, truncated, _ = env.step(action)
            tracker.update(env.supermimic_transition)
            if tracker.complete:
                break
            if (step + 1) % 500 == 0:
                finished = sum(row is not None for row in tracker.results)
                print(
                    f"Evaluation batch {start // env.num_envs + 1}: step {step + 1}, "
                    f"finished {finished}/{len(ids)}, elapsed {time.perf_counter() - started:.1f}s",
                    flush=True,
                )
            ref, _ = command.reference_bank.frames(command.motion_indices, command.time_steps, 1)
            history.push(obs["state"], obs["context"], ref[:, 0], terminated | truncated)
        if not tracker.complete:
            raise RuntimeError("Evaluation exhausted clip length without a result")
        results.extend(tracker.results)
        print(f"Evaluated {len(results)}/{command.num_motions} motions", flush=True)
    return sorted(results, key=lambda row: row["motion_id"])


def write_report(results, output, *, checkpoint, seed):
    if not results:
        raise ValueError("Cannot report an empty motion library")
    summary = dict(
        checkpoint=str(Path(checkpoint).resolve()),
        seed=seed,
        protocol="each motion once, first frame, noise off, friction=1, no time limit",
        motions=len(results),
        completed=sum(row["completed"] for row in results),
        failed=sum(row["failed"] for row in results),
        success_rate=sum(row["completed"] for row in results) / len(results),
        mean_normalized_return=sum(row["normalized_return"] for row in results) / len(results),
    )
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(dict(summary=summary, motions=results), indent=2) + "\n")
    with output.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    return summary
