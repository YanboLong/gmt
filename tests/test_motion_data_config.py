"""用途：验证单 YAML 的公共索引筛选、目录权重、v0/v1 加载及续训兼容。

使用方式（仓库根目录）：
    PYTHONPATH=source/whole_body_tracking python -m pytest -q tests/test_motion_data_config.py

参数说明：-q 精简输出；-k 表达式筛选用例；-s 显示日志。
tmp_path 为 pytest 隔离的临时目录；固定输入与权重由用例定义，无额外参数。
不连接远端、不启动 GPU 仿真；部分用例使用真实小 NPZ 和生产 MotionCommand。
"""

import json
from unittest.mock import patch

import pytest
import torch
import yaml

from whole_body_tracking.utils.motion_catalog import catalogue_digest, load_catalogue
from whole_body_tracking.utils.motion_config import read_data_config
from whole_body_tracking.utils.motion_data import resolve_motion_source
from whole_body_tracking.utils.motion_sampling_weights import SamplingWeights


def metadata(tmp_path):
    motions = [
        {"path": path, "dataset": 0, "frames": 100, "fps": 50., "size_bytes": 1000}
        for path in ("v1/bones-seed/a.npz", "v1/bones-seed/nested/b.npz", "v1/xsens/c.npz",
                     "v2/d.npz", "v3/e.npz", "v5/f.npz")
    ]
    index = tmp_path / "index.json"
    index.write_text(json.dumps({"schema": "gmt-motion-index-v1", "root": "data",
                                 "datasets": [{"name": "motions", "weight": None}], "motions": motions}))
    return index


def config(tmp_path, datasets=None, **extra):
    path = tmp_path / "data.yaml"
    path.write_text(yaml.safe_dump({"index": "index.json", "datasets": datasets or [
        {"path": "v1", "weight": 1}, {"path": "v2", "weight": 1}], **extra}))
    return path


def test_subset_and_nested_groups_use_only_index_without_scanning_or_mutating(tmp_path):
    index = metadata(tmp_path)
    original = index.read_bytes()
    source = config(tmp_path, [{"path": "v1", "weight": 1}, {"path": "v1/bones-seed", "weight": 3},
                               {"path": "v2", "weight": 4}])
    # NPZs deliberately do not exist: selection is solely an in-memory index operation.
    with patch("pathlib.Path.rglob", side_effect=AssertionError("directory scan")), \
         patch("whole_body_tracking.utils.motion_catalog.read_motion_metadata", side_effect=AssertionError("NPZ read")):
        selected = load_catalogue(source)
        files, infos = resolve_motion_source(source)
    assert len(selected["motions"]) == len(files) == len(set(files)) == 4
    assert [len(members) for _, _, members in infos] == [1, 2, 1]
    assert [m["dataset"] for m in selected["motions"]] == [0, 1, 1, 2]
    assert all("/v3/" not in f and "/v5/" not in f for f in files)
    sampler = SamplingWeights(selected, source)
    torch.testing.assert_close(sampler.apply(torch.ones(4)), torch.tensor([.125, .1875, .1875, .5]))
    assert index.read_bytes() == original


def test_one_yaml_applies_directory_shares_and_portable_root(tmp_path):
    metadata(tmp_path)
    source = config(tmp_path, root="relocated", directory_weights={"v1": {"bones-seed": 3, "__other__": 1}})
    selected = load_catalogue(source)
    assert selected["root"] == str(tmp_path / "relocated")
    sampler = SamplingWeights(selected, source)
    torch.testing.assert_close(sampler.apply(torch.ones(4)), torch.tensor([.1875, .1875, .125, .5]))
    assert load_catalogue(source, data_root=tmp_path / "override")["root"] == str(tmp_path / "override")


def test_plain_directory_and_config_directory_remain_supported(tmp_path):
    assert read_data_config(tmp_path) is None
    metadata(tmp_path)
    source = config(tmp_path)
    source.rename(tmp_path / "config.yaml")
    selected = load_catalogue(tmp_path)
    assert len(selected["motions"]) == 4
    assert SamplingWeights(selected, tmp_path).source_names == ["v1", "v2"]


def test_legacy_equal_index_and_single_yaml_have_same_checkpoint_identity(tmp_path):
    index = metadata(tmp_path)
    source = config(tmp_path)
    selected = load_catalogue(source)
    # Construct the historical per-version *_equal.json independently of the selector.
    original = json.loads(index.read_text())
    legacy = dict(original, root="/another/mount", datasets=[
        {"name": "v1", "weight": 1.0}, {"name": "v2", "weight": 1.0}],
        motions=[dict(m, dataset=(0 if i < 3 else 1)) for i, m in enumerate(original["motions"][:4])])
    assert catalogue_digest(legacy) == catalogue_digest(selected)
    assert SamplingWeights(legacy).config_digest == SamplingWeights(selected, source).config_digest
    before = index.read_bytes()
    source = config(tmp_path, [{"path": "v1", "weight": 3}, {"path": "v2", "weight": 1}])
    assert catalogue_digest(load_catalogue(source)) != catalogue_digest(legacy)
    assert index.read_bytes() == before


def test_single_yaml_uses_relative_full_library_category_manifest(tmp_path):
    index = metadata(tmp_path)
    from whole_body_tracking.utils.motion_sampling_weights import CATEGORIES
    rows = []
    labels = ["walk", "kneel", "walk", "standing", "run", "jump"]
    for motion, label in zip(json.loads(index.read_text())["motions"], labels):
        counts = dict.fromkeys(CATEGORIES, 0)
        counts[label] = motion["frames"]
        rows.append(dict(motion, frames_by_class=counts))
    (tmp_path / "classes.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    source = config(tmp_path, category_weights={"walk": 3, "kneel": 1}, category_manifest="classes.jsonl")
    sampler = SamplingWeights(load_catalogue(source), source)
    torch.testing.assert_close(sampler.apply(torch.ones(4)), torch.tensor([.1875, .125, .1875, .5]))


@pytest.mark.parametrize("entries", [
    [{"path": "v9", "weight": 1}], [{"path": "v1/bones", "weight": 1}],
    [{"path": "v1"}, {"path": "v1/"}], [{"path": "../v1"}], [{"path": "/v1"}],
    [{"path": "v1", "weight": 0}], [{"path": "v1", "weight": True}],
    [{"path": "v1", "weight": 1}, {"path": "v2"}],
])
def test_bad_selections_fail_instead_of_silently_changing_data(tmp_path, entries):
    metadata(tmp_path)
    with pytest.raises(ValueError):
        load_catalogue(config(tmp_path, entries))


def test_config_rejects_unknown_keys_and_changed_selection_between_readers(tmp_path):
    metadata(tmp_path)
    with pytest.raises(ValueError, match="accepts"):
        read_data_config(config(tmp_path, dataset_weights={"v1": 1}))
    source = config(tmp_path)
    selected = load_catalogue(source)
    config(tmp_path, [{"path": "v1", "weight": 2}])
    with pytest.raises(ValueError, match="changed"):
        SamplingWeights(selected, source)


def test_v0_full_load_and_v1_pool_use_the_same_yaml_and_resume(tmp_path):
    from test_motion_pool import make_command, write_motion
    from whole_body_tracking.utils.motion_catalog import build_catalogue, write_catalogue
    from whole_body_tracking.tasks.tracking.mdp.commands import MotionCommand

    for group in ("v1/bones-seed", "v1/xsens", "v2"):
        for i in range(3):
            write_motion(tmp_path / "data" / group / f"{i}.npz", 20 + i)
    write_catalogue(build_catalogue(tmp_path / "data"), tmp_path / "index.json")
    source = config(tmp_path, directory_weights={"v1": {"bones-seed": 3, "__other__": 1}})
    kwargs = dict(pool_sampling_strategy="s0_native", max_motions_per_rank=2, max_frames_per_rank=100)
    pooled = make_command(source, **kwargs)
    full = MotionCommand(pooled.cfg, pooled._env)
    assert pooled.native_sampler.num_motions == full.num_motions == 9
    assert pooled.num_motions <= 2
    probabilities = full._clip_sampling_terms()["weights"]
    torch.testing.assert_close(probabilities[:3].sum(), torch.tensor(.375))
    torch.testing.assert_close(probabilities[3:6].sum(), torch.tensor(.125))
    torch.testing.assert_close(probabilities[6:].sum(), torch.tensor(.5))
    state = pooled.sampling_checkpoint_state()
    restored = make_command(source, **kwargs)
    assert restored.validate_pool_checkpoint(state["contract"])
    restored.restore_sampling_checkpoint(state)
    restored.mark_resumed()
    assert restored.prepare_iteration(1)
    assert restored.pool_plan == pooled.pool_plan
    config(tmp_path, [{"path": "v2", "weight": 1}])
    changed = make_command(source, **kwargs)
    assert changed.native_sampler.num_motions == 3
    assert not changed.validate_pool_checkpoint(state["contract"])
    with pytest.raises(RuntimeError, match="already contains weights"):
        make_command(source, sampling_config=str(source), **kwargs)
