"""用途：验证新实验时间戳、DLC 稳定任务绑定、显式续训和故障时拒绝清零。

使用：PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=source/whole_body_tracking
python -m pytest -q tests/test_experiment_run.py
参数：-q 精简输出；-k 按名称筛选；-s 打印日志。tmp_path 为隔离目录，
now 注入北京时间，launch_id 模拟 DLC 任务身份。全部使用 CPU 临时 checkpoint；
不启动模拟器、不访问远端、不修改正式训练目录。并发用例检查文件锁只创建一个 run。
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import errno
import json
from pathlib import Path

import pytest
import torch

from whole_body_tracking.utils import experiment_run as runs
from whole_body_tracking.utils import checkpoint_transaction as tx


NOW = datetime(2026, 11, 26, 12, 34, 56)


def parent(path, value=1):
    torch.save({"model_state_dict": {"value": torch.tensor([value])}, "iter": 79001}, path)
    return path


def save(run, step):
    folder = Path(run) / f"model_{step}"
    folder.mkdir()
    path = folder / f"model_{step}.pt"
    torch.save({"model_state_dict": {}, "optimizer_state_dict": {}, "iter": step}, path)
    marker = tx.checkpoint_manifest(path.name, step, 1, {path.name: tx.fingerprint(path)}, False)
    marker["layout"] = "directory"
    tx.write_json(folder / "complete.json", marker)
    return str(path)


def resolve(root, **kwargs):
    return runs.resolve_experiment_run(root, "test03", 32, now=NOW, **kwargs)


def test_new_random_run_is_timestamped_and_collisions_get_suffix(tmp_path):
    first = resolve(tmp_path)
    second = resolve(tmp_path)
    assert first == (None, str(tmp_path / "2026-11-26_12-34-56_test03"))
    assert second == (None, first[1] + "_01")
    assert not (tmp_path / "_launches").exists()


def test_timestamp_is_beijing_independent_of_host_timezone(tmp_path):
    _, actual = runs.resolve_experiment_run(tmp_path, "", 1, now=datetime(2026, 11, 26, 1, 2, 3, tzinfo=timezone.utc))
    assert Path(actual).name == "2026-11-26_09-02-03"


def test_same_name_different_jobs_never_recover_each_other(tmp_path):
    first = resolve(tmp_path, launch_id="dlcfirst")
    save(first[1], 500)
    second = resolve(tmp_path, launch_id="dlcsecond")
    assert second[0] is None and second[1] != first[1]
    assert resolve(tmp_path, launch_id="dlcfirst")[0].endswith("model_500/model_500.pt")


def test_restart_before_first_save_uses_same_parent_and_actual_run(tmp_path):
    source = parent(tmp_path / "parent.pt")
    first = resolve(tmp_path, initial_checkpoint=source, launch_id="job")
    second = resolve(tmp_path, initial_checkpoint=source, launch_id="job")
    assert first == second
    parent(source, value=2)
    with pytest.raises(ValueError, match="parent differs"):
        resolve(tmp_path, initial_checkpoint=source, launch_id="job")


def test_bound_child_restores_own_latest_even_without_parent(tmp_path):
    source = parent(tmp_path / "parent.pt")
    _, actual = resolve(tmp_path, initial_checkpoint=source, launch_id="job")
    save(actual, 500)
    latest = save(actual, 1000)
    source.unlink()
    assert resolve(tmp_path, initial_checkpoint=source, launch_id="job") == (latest, actual)


def test_binding_parent_mode_cannot_change_before_first_save(tmp_path):
    _, actual = resolve(tmp_path, launch_id="job")
    source = parent(tmp_path / "parent.pt")
    with pytest.raises(ValueError, match="parent differs"):
        resolve(tmp_path, initial_checkpoint=source, launch_id="job")
    assert resolve(tmp_path, launch_id="job") == (None, actual)


def test_auto_false_never_reuses_job_binding(tmp_path):
    first = resolve(tmp_path, launch_id="job", auto_resume=False)
    second = resolve(tmp_path, launch_id="job", auto_resume=False)
    assert first[1] != second[1] and not (tmp_path / "_launches").exists()


def test_concurrent_first_call_publishes_one_timestamped_run(tmp_path):
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(lambda _: resolve(tmp_path, launch_id="job"), range(8)))
    assert len(set(results)) == 1
    assert len(list(tmp_path.glob("2026-*"))) == 1
    assert json.loads((tmp_path / "_launches/job.json").read_text())["run"] == Path(results[0][1]).name


@pytest.mark.parametrize("failure", ["corrupt", "unpublished", "missing_run", "bad_json", "bad_schema"])
def test_broken_bound_run_never_falls_back_to_iteration_zero(tmp_path, failure):
    _, actual = resolve(tmp_path, launch_id="job")
    if failure == "corrupt":
        Path(save(actual, 0)).write_bytes(b"corrupt")
    elif failure == "unpublished":
        (Path(actual) / "model_0").mkdir()
    elif failure == "missing_run":
        Path(actual).rmdir()
    elif failure == "bad_json":
        (tmp_path / "_launches/job.json").write_text("{")
    else:
        (tmp_path / "_launches/job.json").write_text("[]")
    with pytest.raises((ValueError, FileNotFoundError)):
        resolve(tmp_path, launch_id="job")
    assert len(list(tmp_path.glob("2026-*"))) == int(failure != "missing_run")


def test_latest_skips_corrupt_save_but_requires_one_complete_save(tmp_path):
    _, actual = resolve(tmp_path, launch_id="job")
    first = save(actual, 500)
    Path(save(actual, 1000)).write_bytes(b"corrupt")
    assert resolve(tmp_path, launch_id="job") == (first, actual)
    Path(first).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="refusing"):
        resolve(tmp_path, launch_id="job")


def test_explicit_resume_reuses_actual_directory_and_rejects_older_point(tmp_path):
    run = tmp_path / "old"; run.mkdir()
    save(run, 500)
    latest = save(run, 1000)
    for selector in ("latest", "model_1000", "model_1000.pt"):
        assert resolve(tmp_path, resume_run="old", checkpoint=selector) == (latest, str(run))
    with pytest.raises(ValueError, match="older checkpoint"):
        resolve(tmp_path, resume_run="old", checkpoint="model_500")
    with pytest.raises(FileNotFoundError):
        resolve(tmp_path, resume_run="missing")


def test_bound_resume_advances_past_initial_explicit_checkpoint(tmp_path):
    run = tmp_path / "old"; run.mkdir()
    save(run, 500)
    resolve(tmp_path, resume_run="old", checkpoint="model_500", launch_id="job")
    latest = save(run, 1000)
    assert resolve(tmp_path, resume_run="old", checkpoint="model_500", launch_id="job") == (latest, str(run))
    with pytest.raises(ValueError, match="different resume run"):
        resolve(tmp_path, resume_run="other", launch_id="job")


def test_bound_resume_with_deleted_all_saves_cannot_become_fresh(tmp_path):
    import shutil
    run = tmp_path / "old"; run.mkdir()
    save(run, 500)
    resolve(tmp_path, resume_run="old", launch_id="job")
    shutil.rmtree(run / "model_500")
    with pytest.raises(ValueError, match="refusing"):
        resolve(tmp_path, resume_run="old", launch_id="job")


def test_malformed_binding_is_rejected_even_if_a_child_checkpoint_exists(tmp_path):
    _, actual = resolve(tmp_path, launch_id="job")
    save(actual, 500)
    path = tmp_path / "_launches/job.json"
    binding = json.loads(path.read_text())
    binding["initial_checkpoint"] = {"sha256": "bad"}
    path.write_text(json.dumps(binding))
    with pytest.raises(ValueError, match="Invalid initialization identity"):
        resolve(tmp_path, launch_id="job")


def test_binding_write_failure_is_fatal_and_never_publishes_partial_json(tmp_path, monkeypatch):
    def no_space(*_):
        raise OSError(errno.ENOSPC, "full")
    monkeypatch.setattr(runs.os, "replace", no_space)
    with pytest.raises(OSError, match="full"):
        resolve(tmp_path, launch_id="job")
    assert not (tmp_path / "_launches/job.json").exists()
    assert not list((tmp_path / "_launches").glob("*.tmp-*"))


@pytest.mark.parametrize("kwargs", [
    {"resume_run": "../other"}, {"launch_id": "../other"},
    {"initial_checkpoint": "parent", "resume_run": "old"}, {"checkpoint": "model_5"},
])
def test_invalid_selection_fails_before_creating_a_run(tmp_path, kwargs):
    with pytest.raises(ValueError):
        resolve(tmp_path, **kwargs)
    assert not list(tmp_path.glob("2026-*"))


def test_resume_symlink_cannot_escape_log_root(tmp_path):
    root = tmp_path / "root"; root.mkdir()
    other = tmp_path / "other"; other.mkdir()
    (root / "escape").symlink_to(other, target_is_directory=True)
    with pytest.raises(ValueError, match="directly under"):
        resolve(root, resume_run="escape")


def test_dlc_identity_prefers_explicit_job_identity_and_normalizes_hosts():
    assert runs.dlc_launch_id({"GMT_LAUNCH_ID": "manual", "DLC_JOB_ID": "dlca"}, "host") == "manual"
    assert runs.dlc_launch_id({"DLC_JOB_ID": "dlca"}, "host") == "dlca"
    assert runs.dlc_launch_id({"PAI_DLC_JOB_ID": "dlcb"}, "host") == "dlcb"
    for role in ("master", "worker", "aimaster"):
        assert runs.dlc_launch_id({}, f"dlc123abc-{role}-2.cluster") == "dlc123abc"
    assert runs.dlc_launch_id({}, "dsw-396749-fb8f7b99b-skp9x") is None
    with pytest.raises(ValueError):
        runs.dlc_launch_id({"GMT_LAUNCH_ID": "../../bad"}, "host")
