r"""用途：
Regression checks for pool-boundary state, normalization and global metrics.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_pool_training_repair.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    circular：是否启用循环缓冲区/环形历史分支。由 pytest 自动枚举，不是 CLI 参数。
    tmp_path：pytest 为每个用例创建并隔离的临时目录；无需命令行传入。
    分布式用例使用 CPU/Gloo 子进程，需要允许本机 socket；不启动 DLC。
"""

import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from test_motion_pool import make_catalogue, make_command
from test_nonfinite_rollout_recovery import _Environment, _runner
from whole_body_tracking.rsl_rl.modules.normalizer import EmpiricalNormalization
from whole_body_tracking.rsl_rl.utils.pool_training import EpisodeMetrics, preserve_observation_history
from whole_body_tracking.utils.motion_pool import build_motion_pool_plan


def test_rolling_pool_overlap_disjoint_ranks_and_complete_coverage():
    groups = [0] * 89 + [1] * 139
    plans = lambda epoch, rank: build_motion_pool_plan(
        groups, max_motions_per_rank=16, epoch=epoch, rank=rank, world_size=2,
        seed=42, replacement_fraction=.25, motion_lengths=[10] * len(groups), max_frames_per_rank=160)
    covered = set()
    previous = [set(), set()]
    for epoch in range(plans(0, 0).coverage_epochs):
        current = []
        for rank in range(2):
            plan = plans(epoch, rank)
            chosen = set(plan.global_indices)
            if epoch:
                assert len(chosen - previous[rank]) == sum(plan.replacement_counts.values())
            covered.update(chosen)
            current.append(chosen)
        assert current[0].isdisjoint(current[1])
        previous = current
    assert covered == set(range(len(groups)))


def test_frame_budget_does_not_charge_every_clip_for_one_outlier():
    plan = build_motion_pool_plan([0] * 100, max_motions_per_rank=16, epoch=0, rank=0,
                                  world_size=1, seed=0, motion_lengths=[1000] + [10] * 99,
                                  max_frames_per_rank=1200)
    assert len(plan.global_indices) == 16  # The old max-length bound allowed only one.


def test_fixed_eval_set_and_assignments_ignore_adaptive_weights(tmp_path):
    import importlib.util
    from whole_body_tracking.utils.motion_catalog import load_catalogue

    spec = importlib.util.spec_from_file_location("fixed_eval", Path(__file__).parents[1] / "tools/build_fixed_motion_eval.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    index = make_catalogue(tmp_path, n=12)
    catalogue = load_catalogue(index)
    selected = tool.select_fixed_catalogue(catalogue, 4, 17)
    assert selected == tool.select_fixed_catalogue(catalogue, 4, 17)
    assert len(selected["motions"]) == 4
    assert not selected["monitoring_set"]["held_out"]
    command = make_command(index, fixed_eval_assignments=True, play_mode=True)
    command.adaptive_weights[:] = torch.tensor([0., 1.])
    command._assign_motion(torch.arange(3))
    assert command.motion_indices.tolist() == [0, 1, 0]
    assert not command.prepare_iteration(100)


def test_rotation_retains_identity_frames_statistics_and_reloads_evicted_state(tmp_path):
    command = make_command(make_catalogue(tmp_path, n=12), max_motions_per_rank=4,
                           max_frames_per_rank=1000, pool_replacement_fraction=.25)
    old = command.pool_plan.global_indices
    command.motion_indices[:] = torch.tensor([0, 1, 2])
    command.time_steps[:] = torch.tensor([3, 4, 5])
    command.start_time_steps[:] = 1
    command.bin_failed_counts.fill_(7)
    command.motion_assigned_counts.fill_(9)
    assert command.prepare_iteration(2)
    new = command.pool_plan.global_indices
    assert len(set(old) & set(new)) == 3
    for env in range(3):
        if old[env] in new:
            local = command.motion_indices[env].item()
            assert new[local] == old[env]
            assert command.time_steps[env] == env + 3
            assert command.start_time_steps[env] == 1
            assert command.motion_assigned_counts[local] == 9
            assert (command.bin_failed_counts[local, :command.bin_counts[local]] == 7).all()
        else:
            assert env in command._pool_reset_env_ids
    # A cached, evicted clip retains its statistics even while absent from GPU.
    sidecar = command.sampling_checkpoint_state()
    restored = make_command(tmp_path / "index.json", max_motions_per_rank=4,
                            max_frames_per_rank=1000, pool_replacement_fraction=.25)
    restored.restore_sampling_checkpoint(sidecar)
    restored.mark_resumed()
    assert restored.prepare_iteration(2)
    assert restored.pool_plan == command.pool_plan
    assert torch.equal(restored.motion_assigned_counts, command.motion_assigned_counts)
    assert restored._pool_reset_env_ids.numel() == restored.num_envs
    # Same catalogue can be explicitly replanned; silent changes remain errors.
    changed = dict(sidecar["contract"], max_frames=1)
    with pytest.raises(ValueError, match="explicitly"):
        restored.validate_pool_checkpoint(changed)
    restored.cfg.pool_resume_replan = True
    assert restored.validate_pool_checkpoint(changed) is False
    with pytest.raises(ValueError, match="same catalogue"):
        restored.validate_pool_checkpoint(dict(changed, catalogue_hash="different"))


def test_reset_critic_is_normalized_without_changing_count():
    env = _Environment()
    env.metric = torch.zeros(1)
    runner = _runner(env)
    runner.privileged_obs_normalizer = EmpiricalNormalization(1)
    norm = runner.privileged_obs_normalizer
    norm._mean.fill_(3)
    norm._std.fill_(2)
    env.get_observations = lambda: {"policy": torch.full((1, 1), 7.), "critic": torch.full((1, 1), 7.)}
    _, critic, _ = runner._reset_after_discard()
    assert critic.item() == pytest.approx(4 / 2.01)
    assert norm.count == 0


def test_runner_partial_reset_keeps_other_observations_and_clears_artificial_log():
    env = _Environment()
    env.num_envs = 2
    env.unwrapped = env
    artificial = {"log": {"Episode_Reward/test": -100.}}
    seen = []

    def reset(env_ids):
        seen.append(env_ids.tolist())
        return {"policy": torch.full((2, 1), 7.), "critic": torch.full((2, 1), 7.)}, artificial

    env.reset = reset
    runner = _runner(env)
    runner.privileged_obs_normalizer = EmpiricalNormalization(1)
    runner.privileged_obs_normalizer._mean.fill_(3)
    runner.privileged_obs_normalizer._std.fill_(2)
    masks = []
    runner.alg.policy.reset = lambda mask: masks.append(mask.clone())
    old = (torch.full((2, 1), 11.), torch.full((2, 1), 13.), None)
    actor, critic, _ = runner._reset_after_discard(torch.tensor([0]), old)
    assert seen == [[0]]
    assert masks[0].tolist() == [True, False]
    assert actor[:, 0].tolist() == [7., 11.]
    assert critic[0, 0].item() == pytest.approx(4 / 2.01)
    assert critic[1, 0] == 13
    assert not artificial


def test_external_reset_refreshes_reference_geometry_without_advancing_frames():
    from whole_body_tracking.tasks.tracking.mdp.commands import MotionCommand
    quat = torch.tensor([[0., 0., 0., 1.]]).repeat(2, 1)
    command = SimpleNamespace(
        _num_bodies=1, anchor_pos_w=torch.tensor([[0., 0., 2.], [0., 0., 3.]]),
        anchor_quat_w=quat, robot_anchor_pos_w=torch.tensor([[10., 20., 2.], [30., 40., 3.]]),
        robot_anchor_quat_w=quat, body_pos_w=torch.tensor([[[1., 0., 2.]], [[1., 0., 3.]]]),
        body_quat_w=quat[:, None], _delta_pos_w=torch.zeros(2, 1, 3),
        body_pos_relative_w=torch.zeros(2, 1, 3), body_quat_relative_w=torch.zeros(2, 1, 4),
        time_steps=torch.tensor([0, 57]),
    )
    MotionCommand._refresh_relative_body_poses(command, torch.tensor([0]))
    assert command.body_pos_relative_w[:, 0].tolist() == [[11., 20., 2.], [0., 0., 0.]]
    assert command.time_steps.tolist() == [0, 57]


@pytest.mark.parametrize("circular", [False, True])
def test_partial_reset_preserves_unaffected_observation_history(circular):
    from whole_body_tracking.tasks.tracking.mdp import observations

    values = torch.arange(12.).reshape(3, 2, 2)
    buffer = SimpleNamespace(_buffer=values.clone(), _num_pushes=torch.tensor([5, 5]))
    if circular:
        buffer._pointer = 1
    env = SimpleNamespace(num_envs=2, device="cpu",
                          observation_manager=SimpleNamespace(_group_obs_term_history_buffer={"a": {"h": buffer}}))
    key = (id(env), "test")
    observations._proprioception_buffers[key] = torch.arange(12.).reshape(2, 3, 2)
    old_custom = observations._proprioception_buffers[key].clone()
    try:
        with preserve_observation_history(env, torch.tensor([0])):
            buffer._buffer.fill_(-1)
            buffer._num_pushes[:] = 1
            if circular:
                buffer._pointer = 2
            observations._proprioception_buffers[key] = torch.zeros(2, 3, 2)
        expected = torch.roll(values[:, 1], 1, 0) if circular else values[:, 1]
        assert torch.equal(buffer._buffer[:, 1], expected)
        assert (buffer._buffer[:, 0] == -1).all()
        assert buffer._num_pushes.tolist() == [1, 5]
        assert torch.equal(observations._proprioception_buffers[key][1], old_custom[1])
    finally:
        observations._proprioception_buffers.pop(key)


def test_deferred_normalization_rollout_transform_and_rollback():
    norm = EmpiricalNormalization(1)
    norm.defer_updates = True
    state = {key: value.clone() for key, value in norm.state_dict().items()}
    inputs = torch.tensor([[2.], [4.]])
    assert torch.allclose(norm(inputs), inputs / 1.01)
    assert norm.count == 0
    norm.load_state_dict(state)  # rejected rollout must not enter the next merge
    norm(torch.tensor([[6.], [8.]]))
    norm.synchronize()
    assert norm.count == 2
    assert norm.mean.item() == 7
    assert norm.std.item() == 1
    norm.synchronize()
    assert norm.count == 2


def test_sampling_sidecars_do_not_shadow_auto_selected_model(tmp_path):
    from whole_body_tracking.utils.checkpoint_paths import get_checkpoint_path
    runner = _runner(_Environment())
    runner.disable_logs = False
    command = SimpleNamespace(prepare_iteration=lambda _: False, pool_rank=0,
                              sampling_checkpoint_state=lambda: {"rank": 0, "saved": True})
    runner.env.command_manager = SimpleNamespace(active_terms=["motion"], get_term=lambda _: command)
    runner.save = lambda path: Path(path).touch()
    checkpoint = tmp_path / "model_500.pt"
    runner._save_training_checkpoint(str(checkpoint))
    # Exercise the same resolver used by train/play, not the removed flat glob.
    selected = get_checkpoint_path(tmp_path.parent, tmp_path.name, "model_.*.pt")
    assert selected == str(tmp_path / checkpoint.stem / checkpoint.name)
    from whole_body_tracking.utils.checkpoint_transaction import read_sampling_checkpoint
    state = read_sampling_checkpoint(checkpoint, 0)
    assert state["rank"] == 0 and state["saved"]


def _distributed_worker(rank, rendezvous):
    dist = torch.distributed
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2,
                            timeout=datetime.timedelta(seconds=25))
    try:
        norm = EmpiricalNormalization(1)
        norm.defer_updates = True
        local = torch.tensor([[1.], [3.]]) if rank == 0 else torch.tensor([[5.]])
        for repeat in range(2):
            with torch.inference_mode():
                norm(local)
            norm.synchronize()
            assert norm.count == 3 * (repeat + 1)
            assert norm.mean.item() == pytest.approx(3)
            assert norm._var.item() == pytest.approx(8 / 3)
        metrics = EpisodeMetrics("cpu")
        # Unequal completed episode counts: average must be (1+3+5)/3, not 3.5.
        vector = local.flatten()
        with torch.inference_mode():
            metrics.record(vector, torch.arange(len(vector)), vector, vector * 10,
                           {"Episode/score": vector.mean()})
        result, reward, length = metrics.reduce()
        assert reward == [3.]
        assert length == [30.]
        assert result["Episode/score"] == 3
        assert result["Train/completed_episodes"] == 3
    finally:
        dist.destroy_process_group()


def test_two_rank_normalization_counts_and_episode_weighting(tmp_path):
    import torch.multiprocessing as mp
    context = mp.get_context("spawn")
    workers = [context.Process(target=_distributed_worker, args=(rank, str(tmp_path / "gloo"))) for rank in range(2)]
    try:
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=45)
            assert not worker.is_alive(), "Collectives deadlocked"
            assert worker.exitcode == 0
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
            worker.join(timeout=5)
