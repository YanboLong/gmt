"""用途：验证旧采样 checkpoint 离线转换、逐位校验、中断恢复及安全清理。

使用方式（仓库根目录，GMT Python 环境）：
    PYTHONPATH=source/whole_body_tracking python -m pytest -q tests/test_checkpoint_conversion.py

参数说明：-q 精简输出；-k 表达式筛选用例；-s 显示日志。
tmp_path 为隔离临时目录；native/marker 覆盖策略和旧完成标记组合；
failure 选择故障类型。CLI 用例使用两个 CPU 子进程，不连接远端或读取正式数据。
此文件直接验证旧采样编码迁移内核；新目录发布与整理见 test_checkpoint_directory.py。
转换器保留的 2 GiB 空间预检也适用于测试目录所在文件系统。
"""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

TOOL = Path(__file__).resolve().parents[1] / "tools/convert_sampling_checkpoints.py"
spec = importlib.util.spec_from_file_location("gmt_convert_test", TOOL)
convert = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = convert
spec.loader.exec_module(convert)
codec, transaction = convert.modules()


def make_checkpoint(run, step=10, *, native=True, marker=True, world=2):
    run.mkdir(parents=True, exist_ok=True)
    model = run / f"model_{step}.pt"
    side = run / "motion_pool_state" / model.name
    side.mkdir(parents=True)
    contract = {"world_size": world, "catalogue_hash": "test", "strategy": "s0_native" if native else "coverage"}
    torch.save({"model_state_dict": {"weight": torch.arange(3.)}, "iter": step + 1,
                "actor_optimizer_state_dict": {"state": {}}, "critic_optimizer_state_dict": {"state": {}},
                "motion_pool": contract, "normalization_coverage_start": 3,
                "obs_norm_state_dict": {"mean": torch.zeros(3)}}, model)
    states = []
    files = {model.name: transaction.fingerprint(model)}
    for rank in range(world):
        state = {"rank": rank, "contract": contract, "format": "native-ragged-v1" if native else "ragged-v1",
                 "global_ids": [2, 8], "bin_counts": [1, 2],
                 "statistics": {"motion_sample_counts": torch.tensor([10., 15. + rank]),
                                "bin_failed_counts": torch.tensor([0., -0., 5.]),
                                "bin_total_counts": torch.tensor([3., 5., 20.])}}
        if native:
            state.update(native={"format": "s0-native-v1", "configuration": {"rank": rank, "seed": 42},
                                 "visits": torch.arange(1., 20.), "failures": torch.ones(19),
                                 "generator": torch.Generator().manual_seed(42 + rank).get_state()},
                         selection={"rank": rank, "epoch": 1, "global_indices": (2, 8), "multiplicities": (1, 2)},
                         last_sync=0, draws=torch.arange(3), steps=torch.arange(4))
            state["native"]["visits"][rank] += rank
        states.append(state)
        p = side / f"rank_{rank:05d}.pt"
        torch.save(state, p)
        files[str(p.relative_to(run))] = transaction.fingerprint(p)
    if marker:
        transaction.write_json(run / f".{model.name}.complete.json", {
            "format": "gmt-checkpoint-v1", "iteration": step, "next_iteration": step + 1,
            "world_size": world, "sampling": True, "model": model.name, "files": files})
    return model, states


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("marker", [False, True])
def test_exact_conversion_cleanup_and_independent_resume(tmp_path, native, marker):
    model, states = make_checkpoint(tmp_path / "run", native=native, marker=marker)
    before = model.read_bytes()
    result = convert._convert_flat_checkpoint(model, delete_originals=True)
    assert result["status"] == "converted" and result["deleted_old_bytes"] > 0
    assert model.read_bytes() == before
    manifest = transaction.validate_resume_checkpoint(model, 2)
    for rank, state in enumerate(states):
        codec.assert_state_equal(state, transaction.read_sampling_checkpoint(model, rank, manifest))
    side = model.parent / "motion_pool_state" / model.name
    assert not list(side.glob("rank_*.pt"))
    assert len(list(side.glob("rank_*.pt.gz"))) == 2
    assert (side / codec.BASE_FILENAME).exists() == native
    assert convert._convert_flat_checkpoint(model, delete_originals=True)["deleted_old_bytes"] == 0
    assert convert._convert_flat_checkpoint(model, verify_only=True)["status"] == "verified"
    selected, _ = transaction.resolve_auto_resume(model.parent.parent, "run", "", "", 2)
    assert selected == str(model)


def test_deleted_neighbor_is_not_a_dependency(tmp_path):
    first, _ = make_checkpoint(tmp_path / "run", step=10)
    second, states = make_checkpoint(tmp_path / "run", step=20)
    convert._convert_flat_checkpoint(first, delete_originals=True)
    convert._convert_flat_checkpoint(second, delete_originals=True)
    import shutil
    shutil.rmtree(first.parent / "motion_pool_state" / first.name)
    first.unlink()
    first.with_name("." + first.name + ".complete.json").unlink()
    manifest = convert.verify_new(second)
    codec.assert_state_equal(states[1], transaction.read_sampling_checkpoint(second, 1, manifest))


def test_keep_originals_then_cleanup_is_idempotent(tmp_path):
    model, _ = make_checkpoint(tmp_path / "run")
    old_files = list((model.parent / "motion_pool_state" / model.name).glob("rank_*.pt"))
    assert convert._convert_flat_checkpoint(model)["deleted_old_bytes"] == 0
    assert all(p.exists() for p in old_files)
    assert convert._convert_flat_checkpoint(model, verify_only=True)["deleted_old_bytes"] == 0
    result = convert._convert_flat_checkpoint(model, delete_originals=True)
    assert result["status"] == "already_converted" and result["deleted_old_bytes"] > 0
    assert all(not p.exists() for p in old_files)


@pytest.mark.parametrize("failure", ["missing", "bytes", "rank", "contract"])
def test_invalid_source_never_publishes_or_deletes(tmp_path, failure):
    model, _ = make_checkpoint(tmp_path / "run", marker=False)
    side = model.parent / "motion_pool_state" / model.name
    bad = side / "rank_00001.pt"
    if failure == "missing":
        bad.unlink()
    elif failure == "bytes":
        bad.write_bytes(b"incomplete")
    else:
        state = torch.load(bad, weights_only=True)
        if failure == "rank":
            state["rank"] = 0
        else:
            state["contract"] = {**state["contract"], "catalogue_hash": "wrong"}
        torch.save(state, bad)
    preserved = {p.name: p.read_bytes() for p in side.glob("rank_*.pt")}
    with pytest.raises(Exception):
        convert._convert_flat_checkpoint(model, delete_originals=True)
    assert {p.name: p.read_bytes() for p in side.glob("rank_*.pt")} == preserved
    assert not list(side.glob("*.pt.gz"))
    assert not model.with_name("." + model.name + ".complete.json").exists()


def test_bad_v1_checksum_is_not_recertified(tmp_path):
    model, _ = make_checkpoint(tmp_path / "run")
    p = model.parent / "motion_pool_state" / model.name / "rank_00001.pt"
    state = torch.load(p, weights_only=True)
    state["steps"] += 1
    torch.save(state, p)
    with pytest.raises(ValueError, match="checksum mismatch"):
        convert._convert_flat_checkpoint(model, delete_originals=True)
    assert p.exists()
    assert json.loads(model.with_name("." + model.name + ".complete.json").read_text())["format"] == "gmt-checkpoint-v1"


def test_commit_failure_keeps_originals_and_can_retry(tmp_path, monkeypatch):
    model, _ = make_checkpoint(tmp_path / "run")
    marker = model.with_name("." + model.name + ".complete.json")
    old_marker = marker.read_bytes()
    replace = os.replace
    def fail_marker(source, target):
        if Path(target) == marker:
            raise OSError("injected marker publication failure")
        return replace(source, target)
    with monkeypatch.context() as context:
        context.setattr(convert.os, "replace", fail_marker)
        with pytest.raises(OSError, match="publication"):
            convert._convert_flat_checkpoint(model, delete_originals=True)
    side = model.parent / "motion_pool_state" / model.name
    assert marker.read_bytes() == old_marker
    assert len(list(side.glob("rank_*.pt"))) == 2 and not list(side.glob("*.pt.gz"))
    assert convert._convert_flat_checkpoint(model, delete_originals=True)["status"] == "converted"


def test_failure_after_commit_is_resumable_without_data_loss(tmp_path, monkeypatch):
    model, _ = make_checkpoint(tmp_path / "run")
    with monkeypatch.context() as context:
        context.setattr(convert, "verify_new", lambda _: (_ for _ in ()).throw(OSError("injected interruption")))
        with pytest.raises(OSError, match="interruption"):
            convert._convert_flat_checkpoint(model, delete_originals=True)
    side = model.parent / "motion_pool_state" / model.name
    assert len(list(side.glob("rank_*.pt"))) == 2
    transaction.validate_complete(model, 2)
    assert convert._convert_flat_checkpoint(model, delete_originals=True)["status"] == "already_converted"


def test_signal_immediately_after_marker_rename_keeps_committed_files(tmp_path, monkeypatch):
    model, _ = make_checkpoint(tmp_path / "run")
    marker = model.with_name("." + model.name + ".complete.json")
    replace = os.replace
    def publish_then_interrupt(source, target):
        replace(source, target)
        if Path(target) == marker:
            raise KeyboardInterrupt("after successful rename")
    with monkeypatch.context() as context:
        context.setattr(convert.os, "replace", publish_then_interrupt)
        with pytest.raises(KeyboardInterrupt):
            convert._convert_flat_checkpoint(model, delete_originals=True)
    transaction.validate_complete(model, 2)
    assert convert._convert_flat_checkpoint(model, delete_originals=True)["status"] == "already_converted"


def test_corrupt_new_state_blocks_cleanup(tmp_path):
    model, _ = make_checkpoint(tmp_path / "run")
    convert._convert_flat_checkpoint(model)
    side = model.parent / "motion_pool_state" / model.name
    (side / codec.BASE_FILENAME).write_bytes(b"bad")
    with pytest.raises(ValueError):
        convert._convert_flat_checkpoint(model, delete_originals=True)
    assert len(list(side.glob("rank_*.pt"))) == 2


def test_mutated_original_blocks_all_cleanup(tmp_path):
    model, _ = make_checkpoint(tmp_path / "run")
    convert._convert_flat_checkpoint(model)
    side = model.parent / "motion_pool_state" / model.name
    (side / "rank_00001.pt").write_bytes(b"changed after conversion")
    with pytest.raises(RuntimeError, match="changed since validation"):
        convert._convert_flat_checkpoint(model, delete_originals=True)
    assert len(list(side.glob("rank_*.pt"))) == 2


def test_changed_model_and_updated_manifest_still_fail_source_receipt(tmp_path):
    model, _ = make_checkpoint(tmp_path / "run")
    convert._convert_flat_checkpoint(model)
    state = torch.load(model, weights_only=True)
    state["iter"] += 1
    torch.save(state, model)
    marker = model.with_name("." + model.name + ".complete.json")
    manifest = json.loads(marker.read_text())
    manifest["files"][model.name] = transaction.fingerprint(model)
    transaction.write_json(marker, manifest)
    with pytest.raises(ValueError, match="Root model differs"):
        convert._convert_flat_checkpoint(model, delete_originals=True)
    assert len(list((model.parent / "motion_pool_state" / model.name).glob("rank_*.pt"))) == 2


def test_cli_multiprocess_and_inventory(tmp_path):
    run = tmp_path / "run"
    make_checkpoint(run, step=0, native=False, marker=False)
    make_checkpoint(run, step=10)
    report = tmp_path / "report.jsonl"
    dry = subprocess.run([sys.executable, str(TOOL), str(run)], capture_output=True, text=True, timeout=30)
    assert dry.returncode == 0 and len(dry.stdout.splitlines()) == 2
    assert not list(run.glob(".convert-*"))
    command = [sys.executable, str(TOOL), str(run), "--workers", "2", "--apply", "--training-stopped",
               "--delete-originals", "--report", str(report)]
    result = subprocess.run(command, capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr
    summary = json.loads(report.read_text().splitlines()[-1])
    assert summary["checkpoints"] == 2 and summary["errors"] == 0
    assert not list(run.glob("motion_pool_state/*/rank_*.pt"))


def test_apply_requires_explicit_stopped_flag(tmp_path):
    run = tmp_path / "run"
    make_checkpoint(run)
    result = subprocess.run([sys.executable, str(TOOL), str(run), "--apply"], capture_output=True, text=True)
    assert result.returncode != 0 and "--training-stopped" in result.stderr
