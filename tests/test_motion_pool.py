r"""用途：
Sonic v1 catalogue, bounded loading and collective rotation; no simulator/GPU.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_motion_pool.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    tmp_path：pytest 为每个用例创建并隔离的临时目录；无需命令行传入。
    分布式用例使用 CPU/Gloo 子进程，需要允许本机 socket；不启动 DLC。
"""

import datetime
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from whole_body_tracking.tasks.tracking.mdp.pooled_commands import PooledMotionCommand, PooledMotionCommandCfg
from whole_body_tracking.utils.distributed import all_rank_call, rank_zero_call, require_same
from whole_body_tracking.utils.motion_catalog import (
    build_catalogue, catalogue_digest, load_catalogue, pool_sources, read_motion_metadata, write_catalogue,
)
from whole_body_tracking.utils.motion_pool import build_motion_pool_plan


def write_motion(path, frames, value=0, fps=50):
    path.parent.mkdir(parents=True, exist_ok=True)
    quat = np.zeros((frames, 1, 4), dtype=np.float32)
    quat[..., 3] = 1
    np.savez_compressed(
        path, fps=fps, joint_pos=np.full((frames, 2), value, dtype=np.float32),
        joint_vel=np.zeros((frames, 2)), body_pos_w=np.zeros((frames, 1, 3)),
        body_quat_w=quat, body_lin_vel_w=np.zeros((frames, 1, 3)),
        body_ang_vel_w=np.zeros((frames, 1, 3)), quat_order="xyzw",
        joint_names=["j0", "j1"], body_names=["root"],
    )


def make_catalogue(root, n=8):
    for i in range(n):
        write_motion(root / f"{i}.npz", 10 + i, value=i)
    catalog = build_catalogue(root)
    index = root / "index.json"
    write_catalogue(catalog, index)
    return index


class _Scene(dict):
    env_origins = torch.zeros(3, 3)


def make_command(index, *, log_dir=None, **overrides):
    robot = SimpleNamespace(
        joint_names=["j0", "j1"], body_names=["root"],
        find_bodies=lambda *args, **kwargs: ([0], ["root"]),
    )
    env = SimpleNamespace(
        device="cpu", num_envs=3, max_episode_length=500, scene=_Scene(robot=robot),
        cfg=SimpleNamespace(decimation=1, sim=SimpleNamespace(dt=.02), log_dir=log_dir),
        sim=SimpleNamespace(vis_marker_registry=SimpleNamespace(clear_debug_vis_callback=lambda _: None)),
    )
    cfg = PooledMotionCommandCfg(
        asset_name="robot", motion_file=str(index), anchor_body_name="root", body_names=["root"],
        reference_joint_names=("j0", "j1"), resampling_time_range=(1e9, 1e9),
        max_motions_per_rank=2, max_frames_per_rank=100, pool_interval_iterations=2,
        pool_replacement_fraction=1.0,
        pool_sampling_strategy="coverage",
    )
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return PooledMotionCommand(cfg, env)


def test_metadata_and_portable_index_do_not_read_full_bank(tmp_path):
    index = make_catalogue(tmp_path / "original")
    before = load_catalogue(index)
    moved = tmp_path / "moved"
    index.parent.rename(moved)
    # No stat or ZIP opens when reading an already built index.
    with patch("whole_body_tracking.utils.motion_catalog.read_motion_metadata", side_effect=AssertionError):
        after = load_catalogue(moved / "index.json")
    assert catalogue_digest(before) == catalogue_digest(after)
    assert after["root"] == str(moved)
    assert read_motion_metadata(moved / "0.npz")["frames"] == 10
    with patch("numpy.lib.format.read_array", wraps=np.lib.format.read_array) as read:
        read_motion_metadata(moved / "0.npz")
    assert read.call_count == 1  # scalar FPS only, joint_pos is read via its header.


def test_dataset_priors_and_selected_paths(tmp_path):
    for dataset, count, frames in [("a", 5, 20), ("b", 2, 100)]:
        for i in range(count):
            write_motion(tmp_path / dataset / f"{i}.npz", frames)
    config = tmp_path / "config.yaml"
    config.write_text(f"root: {tmp_path}\ndatasets: [{{path: a}}, {{path: b}}]\n")
    catalogue = build_catalogue(config)
    files, infos = pool_sources(catalogue, [0, 5])
    assert len(files) == 2
    assert [weight for _, weight, _ in infos] == [100, 200]
    config.write_text(f"root: {tmp_path}\ndatasets: [{{path: a, weight: 2}}, {{path: b, weight: 1}}]\n")
    _, infos = pool_sources(build_catalogue(config), [0, 5])
    assert [weight for _, weight, _ in infos] == [2, 1]


def test_native_yaml_priors_match_legacy_index_before_and_after_pool_restore(tmp_path):
    """Moving weights must not alter GMT's uniform/adaptive mixture."""
    import copy
    import yaml

    for dataset, frames in [("a", [15, 25, 40]), ("b", [80, 90, 100])]:
        for i, length in enumerate(frames):
            write_motion(tmp_path / dataset / f"{i}.npz", length)
    inventory = tmp_path / "inventory.yaml"
    inventory.write_text(f"root: {tmp_path}\ndatasets: [{{path: a}}, {{path: b}}]\n")
    catalogue = build_catalogue(inventory)
    index = tmp_path / "all.json"
    write_catalogue(catalogue, index)
    original_index = index.read_bytes()
    legacy_catalogue = copy.deepcopy(catalogue)
    for source in legacy_catalogue["datasets"]:
        source["weight"] = 1.0
    legacy = tmp_path / "equal.json"
    write_catalogue(legacy_catalogue, legacy)
    weights = tmp_path / "weights.yaml"
    weights.write_text(yaml.safe_dump({"dataset_weights": {"a": 1, "b": 1}}))
    options = dict(pool_sampling_strategy="s0_native", max_motions_per_rank=6, max_frames_per_rank=1000)
    old = make_command(legacy, **options)
    new = make_command(index, sampling_config=str(weights), **options)
    assert old.pool_plan == new.pool_plan
    for command in (old, new):
        command.motion_avg_survival_time.copy_(command.motion_effective_lengths * torch.linspace(.1, .9, 6))
        command.motion_avg_tracking_error.copy_(torch.linspace(.01, .3, 6))
        command.motion_tracking_steps.fill_(1000)
        command.set_global_sim_step(1_000_000)
    torch.testing.assert_close(old.motion_sample_weights, new.motion_sample_weights)
    torch.testing.assert_close(old._clip_sampling_terms()["weights"], new._clip_sampling_terms()["weights"])
    assert new.sampling_weights.diagnostics(torch.ones(6))["sources"]["a"]["target"] == .5

    state = new.sampling_checkpoint_state()
    restored = make_command(index, sampling_config=str(weights), **options)
    assert restored.validate_pool_checkpoint(state["contract"])
    restored.restore_sampling_checkpoint(state)
    restored.mark_resumed()
    assert restored.prepare_iteration(1)
    torch.testing.assert_close(restored.motion_sample_weights, new.motion_sample_weights)
    assert index.read_bytes() == original_index

    weights.write_text(yaml.safe_dump({"dataset_weights": {"a": 3, "b": 1}}))
    changed = make_command(index, sampling_config=str(weights), **options)
    assert not changed.validate_pool_checkpoint(state["contract"])
    assert changed.sampling_weights.diagnostics(torch.ones(6))["sources"]["a"]["target"] == .75
    assert index.read_bytes() == original_index


def test_coverage_disjoint_ranks_repeatability_and_frame_bound():
    datasets = [0] * 37 + [1] * 19
    lengths = [10 + i % 7 for i in range(len(datasets))]
    covered = set()
    for epoch in range(20):
        plans = [build_motion_pool_plan(
            datasets, max_motions_per_rank=8, max_frames_per_rank=80, motion_lengths=lengths,
            epoch=epoch, rank=rank, world_size=2, seed=7,
        ) for rank in range(2)]
        assert set(plans[0].global_indices).isdisjoint(plans[1].global_indices)
        for plan in plans:
            assert len(set(plan.global_indices)) == len(plan.global_indices)
            assert len(plan.global_indices) <= 8
            assert sum(lengths[i] for i in plan.global_indices) <= 80
            covered.update(plan.global_indices)
        if epoch + 1 == plans[0].coverage_epochs:
            assert covered == set(range(len(datasets)))
    assert build_motion_pool_plan(datasets, max_motions_per_rank=8, epoch=5, rank=0, world_size=2, seed=7) == (
        build_motion_pool_plan(datasets, max_motions_per_rank=8, epoch=5, rank=0, world_size=2, seed=7)
    )
    small = build_motion_pool_plan([0, 1, 1], max_motions_per_rank=100, epoch=10, rank=7, world_size=8, seed=7)
    assert set(small.global_indices) == {0, 1, 2}
    with pytest.raises(ValueError, match="longest clip"):
        build_motion_pool_plan([0, 1], max_motions_per_rank=2, motion_lengths=[10, 100],
                               max_frames_per_rank=20, epoch=0, rank=0, world_size=1, seed=7)


def test_real_command_loads_only_pool_rotates_and_resumes(tmp_path):
    index = make_catalogue(tmp_path)
    with patch.object(PooledMotionCommand, "_load_motion_file", autospec=True,
                      side_effect=PooledMotionCommand._load_motion_file) as load:
        command = make_command(index, log_dir=tmp_path / "logs")
        assert load.call_count == 2
        snapshots = list((tmp_path / "logs/motion_pools").glob("catalogue_*.json"))
        assert len(snapshots) == 1
        assert catalogue_digest(load_catalogue(snapshots[0])) == command.catalogue_hash
        initial = set(command.motion_files)
        assert command.num_motions == 2
        assert not command.prepare_iteration(1)
        old_tensors = command.motion_tensors
        command.bin_failed_counts.fill_(10)
        command.set_global_sim_step(200)
        assert command.prepare_iteration(2)
        assert load.call_count == 4
        assert old_tensors == {}  # Old GPU bank is released, including all slice references.
        assert set(command.motion_files).isdisjoint(initial)
        assert command._global_sim_step == 200
        assert torch.count_nonzero(command.bin_failed_counts) == 0
        assert command._pool_reset_pending
        command._update_bin_failed_counts(torch.arange(3))
        assert torch.count_nonzero(command.motion_sample_counts) == 0
        assert torch.isfinite(command.get_future_frames("joint_pos", num_future=50)).all()
        receipts = (tmp_path / "logs/motion_pools/rank_00000.jsonl").read_text().splitlines()
        assert len(receipts) == 2
    restored = make_command(index)
    restored.validate_pool_checkpoint(command.pool_checkpoint_state())
    assert restored.prepare_iteration(2)
    assert restored.motion_files == command.motion_files
    state = command.pool_checkpoint_state()
    state["world_size"] = 4
    with pytest.raises(ValueError, match="contract differs"):
        restored.validate_pool_checkpoint(state)


def test_changed_data_and_wrong_fps_fail_early(tmp_path):
    index = make_catalogue(tmp_path)
    catalogue = load_catalogue(index)
    catalogue["motions"][0]["fps"] = 30
    write_catalogue(catalogue, index)
    with pytest.raises(ValueError, match="control rate"):
        make_command(index)
    catalogue["motions"][0]["fps"] = 50
    for motion in catalogue["motions"]:
        motion["size_bytes"] += 1
    write_catalogue(catalogue, index)
    with pytest.raises(RuntimeError, match="changed since indexing"):
        make_command(index)


def _distributed_pool_worker(rank, rendezvous, index):
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2,
                            timeout=datetime.timedelta(seconds=30))
    try:
        command = make_command(index)
        selections = [None, None]
        dist.all_gather_object(selections, command.pool_plan.global_indices)
        assert set(selections[0]).isdisjoint(selections[1])
        assert command.prepare_iteration(2)
        # Object collectives must also be safe within the inference-mode rotation.
        with torch.inference_mode():
            require_same(command.pool_epoch, "epoch")
            with pytest.raises(RuntimeError, match="rank 1.*missing clip"):
                all_rank_call(lambda: (_ for _ in ()).throw(FileNotFoundError("missing clip")) if rank else None)
            with pytest.raises(RuntimeError, match="Rank 0 setup failed"):
                rank_zero_call(lambda: (_ for _ in ()).throw(ValueError("bad index")))
        # A real worker-local disk failure is propagated to both ranks before PPO.
        if rank == 1:
            Path(command.motion_files[0]).unlink()
        with pytest.raises(RuntimeError, match="rank 1.*FileNotFoundError"):
            command._load_motion_bank(command.motion_files, pool_sources(command.catalogue, command.pool_plan.global_indices)[1])
    finally:
        dist.destroy_process_group()


def test_two_process_pool_rotation_and_failure_propagation(tmp_path):
    import torch.multiprocessing as mp

    index = make_catalogue(tmp_path / "data")
    context = mp.get_context("spawn")
    workers = [context.Process(target=_distributed_pool_worker, args=(rank, str(tmp_path / "gloo"), index))
               for rank in range(2)]
    try:
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=45)
            assert not worker.is_alive(), "Pool workers deadlocked"
            assert worker.exitcode == 0
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
                worker.join(timeout=5)


def test_dlc_node_coordinates_become_torchrun_arguments():
    path = Path(__file__).resolve().parents[1] / "scripts/train_dlc.py"
    spec = importlib.util.spec_from_file_location("train_dlc", path)
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    env = {"WORLD_SIZE": "2", "RANK": "1", "MASTER_ADDR": "master", "MASTER_PORT": "29401"}
    args, root, command, child_env = launcher.launch_spec(
        ["--nproc-per-node", "8", "--log-root", "/mnt/shared/logs", "--dry-run", "--",
         "--motion_file", "a path/index.json", "env.commands.motion.max_motions_per_rank=4"], env)
    assert args.dry_run
    assert "--nnodes=2" in command and "--node_rank=1" in command and "--nproc_per_node=8" in command
    assert "a path/index.json" in command
    assert "env.commands.motion.max_motions_per_rank=4" in command
    assert "Tracking-Flat-A3U-Sonic-v1" in command
    assert child_env["GMT_TRAINING_LOG_ROOT"] == "/mnt/shared/logs"
    assert str(root / "source/whole_body_tracking") in child_env["PYTHONPATH"]
    with pytest.raises(ValueError, match="nested launch"):
        launcher.launch_spec([], {"LOCAL_RANK": "0"})
    with pytest.raises(ValueError, match="MASTER_ADDR"):
        launcher.launch_spec(["--nnodes", "2"], {})


def test_v1_hydra_configuration_keeps_v0_mdp_and_accepts_pool_overrides():
    from whole_body_tracking.utils.helpers import resolve_env_cfg_with_presets

    v0, agent0 = resolve_env_cfg_with_presets("Tracking-Flat-A3U-Sonic-v0")
    v1, agent1 = resolve_env_cfg_with_presets("Tracking-Flat-A3U-Sonic-v1", [
        "env.commands.motion.max_motions_per_rank=12", "env.commands.motion.pool_interval_iterations=7",
    ])
    assert v1.commands.motion.max_motions_per_rank == 12
    assert v1.commands.motion.pool_interval_iterations == 7
    before, after = v0.to_dict(), v1.to_dict()
    before.pop("commands")
    after.pop("commands")
    assert before == after
    before, after = agent0.to_dict(), agent1.to_dict()
    assert before.pop("experiment_name") == "a3u_flat_sonic"
    assert after.pop("experiment_name") == "a3u_flat_sonic_v1"
    for key, value in {"global_episode_metrics": True, "synchronize_normalization": True,
                       "normalization_freeze_after_coverage": False, "normalization_until": None}.items():
        before.pop(key)
        assert after.pop(key) == value
    assert before == after
