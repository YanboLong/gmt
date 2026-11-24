r"""用途：
Invalid physics must not masquerade as perfect tracking in training reports.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_supermimic_tracking_metrics.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    本文件无专用命令行参数；测试中的固定输入、随机种子和阈值由用例定义。
"""

import contextlib
import io
import math
from pathlib import Path
import tempfile
from unittest.mock import patch

import torch

from test_supermimic_action_metric import collection_fixture
from whole_body_tracking.supermimic.depth_runner import DepthSuperMimicRunner
from whole_body_tracking.supermimic.diagnostics import MotionStatistics
from whole_body_tracking.supermimic.metrics import TRACKING_METRICS, TrackingStatistics
from whole_body_tracking.supermimic.runner import EpisodeStatistics, SuperMimicRunner
from whole_body_tracking.supermimic.learning.sampling import ReturnSampler


def tracking(values):
    error = torch.tensor(values, dtype=torch.float32)
    return dict(error_body_pos=error, error_anchor_xy=error, error_anchor_rot=error,
                error_body_rot=error, error_joint_pos_rms=error)


def complete_tracking(values):
    return {name: torch.tensor(values, dtype=torch.float32) for name in TRACKING_METRICS}


def test_collection_tracking_pools_valid_samples_across_unequal_batches_before_rmse():
    stats = TrackingStatistics()
    stats.update(complete_tracking([0.0, 2.0, 100.0]), torch.tensor([True, True, False]))
    stats.update(complete_tracking([4.0]))
    values = stats.metrics()
    assert abs(values["motion/error_body_pos"] - 2) < 1e-6
    assert abs(values["anchor_position_error"] - 2) < 1e-6
    assert abs(values["joint_position_rmse"] - math.sqrt(20 / 3)) < 1e-6
    assert values["tracking_valid_samples"] == 3
    assert values["tracking_valid_fraction"] == 0.75


def test_collection_tracking_requires_a_common_finite_transition_sample_set():
    stats = TrackingStatistics()
    values = complete_tracking([2.0, 4.0])
    values["error_body_pos"][1] = float("nan")
    stats.update(values, torch.ones(2, dtype=torch.bool))
    observed = stats.metrics()
    # Every instantaneous metric uses the same valid transition denominator;
    # the finite anchor error from the partially invalid row is also excluded.
    assert observed["anchor_position_error"] == 2
    assert observed["joint_position_rmse"] == 2
    assert observed["tracking_valid_samples"] == 1
    assert observed["tracking_valid_fraction"] == 0.5
    empty = TrackingStatistics()
    empty.update(complete_tracking([0.0, float("nan")]), torch.zeros(2, dtype=torch.bool))
    assert empty.metrics() == {"tracking_valid_samples": 0, "tracking_valid_fraction": 0.0}


def test_flat_and_depth_collect_forward_validity_and_report_valid_pooled_joint_rmse():
    for runner_type in (SuperMimicRunner, DepthSuperMimicRunner):
        runner, _ = collection_fixture(runner_type, [torch.zeros(2, 29) for _ in range(3)], 0)
        original_step = runner.env.step
        samples = iter((([0.0, 100.0], [True, False]),
                        ([2.0, float("nan")], [True, False]),
                        ([0.0, 0.0], [False, False])))

        def step(action):
            result = original_step(action)
            errors, valid = next(samples)
            runner.env.supermimic_tracking_metrics = complete_tracking(errors)
            runner.env.supermimic_transition["physics_valid"] = torch.tensor(valid)
            return result

        runner.env.step = step
        with patch("whole_body_tracking.tasks.supermimic.terrain_mdp.current_terrain_ids",
                   return_value=torch.zeros(2, dtype=torch.long)):
            runner.collect(2)
            values = runner.collection_metrics
            assert abs(values["joint_position_rmse"] - math.sqrt(2)) < 1e-6
            assert values["motion/error_body_pos"] == 1
            assert values["anchor_position_error"] == 1
            assert "root_position_error" not in values
            assert values["tracking_valid_samples"] == 2
            assert values["tracking_valid_fraction"] == 0.5
            for target in (runner.episodes.update, runner.motion_stats.update):
                assert target.call_count == 2
                for call in target.call_args_list:
                    torch.testing.assert_close(call.kwargs["physics_valid"], torch.tensor([True, False]))
            runner.collect(1)
            values = runner.collection_metrics
            assert values["tracking_valid_samples"] == 0
            assert values["tracking_valid_fraction"] == 0
            assert "anchor_position_error" not in values and "joint_position_rmse" not in values
            assert not any(name.startswith("motion/error_") for name in values)


def episode_step(stats, errors, *, valid, done, failed=None):
    n = len(errors)
    failed = done if failed is None else failed
    stats.update(
        torch.full((n,), 0.1), torch.tensor(failed), torch.tensor(done) & ~torch.tensor(failed),
        {"tracking": torch.full((n,), 0.1)}, tracking(errors),
        {"physics_invalid": ~torch.tensor(valid)}, remaining_steps=torch.full((n,), 5),
        physics_valid=torch.tensor(valid),
    )


def test_episode_tracking_uses_valid_frames_but_reward_length_and_failure_keep_all_steps():
    stats = EpisodeStatistics(1, "cpu", reward_terms=("tracking",))
    episode_step(stats, [0.2], valid=[True], done=[False])
    episode_step(stats, [0.0], valid=[False], done=[False])
    episode_step(stats, [0.6], valid=[True], done=[True])
    metrics = stats.metrics()
    assert abs(metrics["motion/ep_error_body_pos"] - 0.4) < 1e-6
    assert abs(metrics["mean_reward"] - 0.3) < 1e-6
    assert abs(metrics["episode_reward/tracking"] - 0.3) < 1e-6
    assert metrics["mean_episode_length"] == 3
    assert metrics["episode_failure_rate"] == 1
    assert stats.tracking_counts["ep_error_body_pos"].item() == 0
    # A later episode gets its own denominator; no retained sums or counts.
    episode_step(stats, [0.8], valid=[True], done=[True])
    assert abs(stats.completed["motion/ep_error_body_pos"][-1] - 0.8) < 1e-6


def test_wholly_invalid_episode_has_no_invented_tracking_error():
    stats = EpisodeStatistics(2, "cpu", reward_terms=("tracking",))
    episode_step(stats, [0.0, 0.5], valid=[False, True], done=[True, True], failed=[True, False])
    metrics = stats.metrics()
    assert metrics["motion/ep_error_body_pos"] == 0.5
    assert metrics["episode_failure_rate"] == 0.5
    assert metrics["termination/physics_invalid"] == 0.5
    assert stats.count == 2
    empty = EpisodeStatistics(1, "cpu", reward_terms=("tracking",))
    episode_step(empty, [float("nan")], valid=[False], done=[True])
    assert not any(name.startswith("motion/") for name in empty.metrics())
    assert empty.metrics()["episode_failure_rate"] == 1


def test_missing_validity_mask_preserves_legacy_episode_statistics():
    stats = EpisodeStatistics(1, "cpu", reward_terms=())
    stats.update(torch.tensor([0.1]), torch.tensor([False]), torch.tensor([True]), {},
                 tracking([0.4]), remaining_steps=torch.tensor([1]))
    assert abs(stats.metrics()["motion/ep_error_body_pos"] - 0.4) < 1e-6


def test_invalid_episodes_advance_the_same_window_without_stale_tracking_values():
    stats = EpisodeStatistics(1, "cpu", window=2, reward_terms=("tracking",))
    episode_step(stats, [0.4], valid=[True], done=[True], failed=[False])
    episode_step(stats, [0.0], valid=[False], done=[True])
    assert abs(stats.metrics()["motion/ep_error_body_pos"] - 0.4) < 1e-6
    assert stats.metrics()["episode_failure_rate"] == 0.5
    episode_step(stats, [0.0], valid=[False], done=[True])
    assert not any(name.startswith("motion/") for name in stats.metrics())
    assert stats.metrics()["episode_failure_rate"] == 1
    assert len(stats.completed["motion/ep_error_body_pos"]) == 2
    episode_step(stats, [0.8], valid=[True], done=[True], failed=[False])
    assert abs(stats.metrics()["motion/ep_error_body_pos"] - 0.8) < 1e-6
    assert stats.metrics()["episode_failure_rate"] == 0.5


def test_motion_tracking_masks_placeholders_without_losing_failures_or_raw_counts():
    stats = MotionStatistics(["data/a.npz", "data/b.npz"], 3, "cpu")
    sampler = ReturnSampler(torch.tensor([51, 51]), 50)
    stats.update(torch.tensor([0, 0, 1]), torch.tensor([False, True, True]),
                 torch.tensor([True, False, False]), tracking([0.4, 0.0, float("nan")]),
                 physics_valid=torch.tensor([True, False, False]))
    rows = stats.snapshot(sampler, 0.02)
    assert [row["file"] for row in rows] == ["a.npz", "b.npz"]
    a, b = rows
    assert abs(a["mpjpe_mm"] - 400) < 1e-4
    assert a["observed_steps"] == 2 and a["valid_tracking_steps"] == 1
    assert a["completed_episodes"] == 2 and a["failure_rate"] == 0.5
    assert b["mpjpe_mm"] is None and b["root_xy_m"] is None and b["joint_rmse_rad"] is None
    assert b["observed_steps"] == 1 and b["valid_tracking_steps"] == 0
    assert b["failure_rate"] == 1
    # Invalid-only report windows retain an existing error estimate, not an EMA
    # toward zero. Raw episode/failure counts still update.
    stats.update(torch.tensor([0, 0, 1]), torch.ones(3, dtype=torch.bool),
                 torch.zeros(3, dtype=torch.bool), tracking([0.0, 0.0, 0.0]),
                 physics_valid=torch.zeros(3, dtype=torch.bool))
    updated = {row["file"]: row for row in stats.snapshot(sampler, 0.02)}
    assert abs(updated["a.npz"]["mpjpe_mm"] - 400) < 1e-4
    assert updated["a.npz"]["observed_steps"] == 4
    assert updated["a.npz"]["valid_tracking_steps"] == 1
    with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()) as output:
        stats.report(sampler, 0.02, directory, 1)
        assert "b.npz" in output.getvalue()
        csv = (Path(directory) / "motion_stats.csv").read_text()
        assert "valid_tracking_steps" in csv
        assert "nan" not in csv.lower()


def test_motion_statistics_restore_valid_counts_and_migrate_legacy_counts():
    stats = MotionStatistics(["a.npz"], 2, "cpu")
    sampler = ReturnSampler(torch.tensor([51]), 50)
    stats.update(torch.zeros(2, dtype=torch.long), torch.zeros(2, dtype=torch.bool),
                 torch.ones(2, dtype=torch.bool), tracking([0.3, 0.0]),
                 physics_valid=torch.tensor([True, False]))
    restored = MotionStatistics(stats.files, 2, "cpu")
    restored.load_state_dict(stats.state_dict())
    torch.testing.assert_close(restored.pending_valid_steps, torch.tensor([1.0]))
    assert restored.snapshot(sampler, 0.02) == stats.snapshot(sampler, 0.02)
    legacy = {key: value for key, value in stats.state_dict().items()
              if key not in ("pending_valid_steps", "total_valid_steps")}
    restored.load_state_dict(legacy)
    torch.testing.assert_close(restored.total_valid_steps, stats.total[:, 0])
    torch.testing.assert_close(restored.pending_valid_steps, stats.pending[:, 0])
