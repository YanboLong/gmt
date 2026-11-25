"""用途：验证采样状态无损压缩、共享基线、逐位恢复和损坏检测。

使用方式（仓库根目录，GMT Python 环境）：
    PYTHONPATH=source/whole_body_tracking python -m pytest -q tests/test_compact_sampling.py

参数说明：-q 精简输出；-k 表达式筛选用例；-s 显示日志。
tmp_path 为隔离临时目录；native 覆盖原生/coverage 状态；changes/mutation
覆盖位模式差异与损坏注入。仅 CPU 和合成数据，不读取正式 checkpoint。
"""

import copy
import gzip
import importlib.util
import struct

import pytest
import torch

from whole_body_tracking.utils import compact_sampling as codec


def state(native=True, rank=0):
    result = {
        "format": "native-ragged-v1" if native else "ragged-v1", "rank": rank,
        "contract": {"version": 3, "world_size": 2, "catalogue_hash": "library"},
        "global_ids": [3, 7], "bin_counts": [2, 3],
        "statistics": {"motion_avg_survival_time": torch.tensor([1., 2.]),
                       "bin_failed_counts": torch.arange(5, dtype=torch.float32)},
        "extra": (None, -0.0, [False, b"exact bytes"]),
    }
    if native:
        result.update(
            native={"format": "s0-native-v1", "configuration": {"rank": rank, "catalogue_hash": "library"},
                    "visits": torch.ones(9), "failures": torch.arange(9, dtype=torch.float32),
                    "generator": torch.Generator().manual_seed(rank).get_state()},
            selection={"rank": rank, "global_indices": (3, 7), "multiplicities": (4, 1)},
            draws=torch.tensor([8, 9]), steps=torch.tensor([10., 11.]), last_sync=79000)
    return result


def write_payload(path, payload):
    with gzip.open(path, "wb", compresslevel=1) as stream:
        torch.save(payload, stream)


@pytest.mark.parametrize("native", [False, True])
def test_round_trip_keeps_all_fields_and_original_unmodified(tmp_path, native):
    original = state(native)
    before = copy.deepcopy(original)
    base = codec.make_native_base(original)
    if native:
        codec.write_native_base(base, tmp_path / codec.BASE_FILENAME)
        base = codec.read_native_base(tmp_path / codec.BASE_FILENAME)
    path = tmp_path / codec.rank_filename(0)
    codec.write_rank_state(original, path, base)
    decoded = codec.read_rank_state(path, base)
    codec.assert_state_equal(original, decoded)
    codec.assert_state_equal(before, original)
    assert codec.state_digest(original) == codec.state_digest(decoded)
    decoded["statistics"]["bin_failed_counts"][0] = -9
    codec.assert_state_equal(before, original)


@pytest.mark.parametrize("changes", ["none", "all", "bits"])
def test_patch_covers_zero_all_and_nan_signed_zero_differences(tmp_path, changes):
    original = state()
    if changes == "bits":
        original["native"]["visits"][:3] = torch.tensor([0x7FC00001, 0, 0x7FC00001], dtype=torch.int32).view(torch.float32)
    base = codec.make_native_base(original)
    changed = copy.deepcopy(original)
    changed["rank"] = changed["native"]["configuration"]["rank"] = 1
    if changes == "all":
        changed["native"]["visits"] += 2
        changed["native"]["failures"] += 3
    elif changes == "bits":
        changed["native"]["visits"][:3] = torch.tensor([0x7FC00002, -2147483648, 0x7FC00001], dtype=torch.int32).view(torch.float32)
    before_base = copy.deepcopy(base)
    path = tmp_path / codec.rank_filename(1)
    codec.write_rank_state(changed, path, base)
    payload = codec._read(path)
    expected = {"none": 0, "all": 9, "bits": 2}[changes]
    assert payload["patches"]["visits"]["indices"].numel() == expected
    codec.assert_state_equal(changed, codec.read_rank_state(path, base))
    codec.assert_state_equal(base, before_base)


def test_wrong_or_mutated_base_rejected(tmp_path):
    original = state()
    base = codec.make_native_base(original)
    path = tmp_path / codec.rank_filename(0)
    codec.write_rank_state(original, path, base)
    altered = copy.deepcopy(original)
    altered["native"]["visits"][0] += 1
    with pytest.raises(ValueError, match="different native baseline"):
        codec.read_rank_state(path, codec.make_native_base(altered))
    base["visits"][0] += 1
    with pytest.raises(ValueError, match="checksum"):
        codec.read_rank_state(path, base)


@pytest.mark.parametrize("mutation", ["negative", "overflow", "duplicate", "unsorted", "dtype", "length", "values_dtype", "schema"])
def test_corrupt_patch_schema_is_rejected(tmp_path, mutation):
    original = state()
    base = codec.make_native_base(original)
    path = tmp_path / codec.rank_filename(0)
    codec.write_rank_state(original, path, base)
    payload = codec._read(path)
    patch = {"indices": torch.tensor([0, 1], dtype=torch.int64), "values": torch.ones(2)}
    if mutation == "negative":
        patch["indices"][0] = -1
    elif mutation == "overflow":
        patch["indices"][-1] = 9
    elif mutation == "duplicate":
        patch["indices"][1] = 0
    elif mutation == "unsorted":
        patch["indices"] = torch.tensor([1, 0])
    elif mutation == "dtype":
        patch["indices"] = patch["indices"].float()
    elif mutation == "length":
        patch["values"] = torch.ones(1)
    elif mutation == "values_dtype":
        patch["values"] = patch["values"].double()
    else:
        patch["unexpected"] = 1
    payload["patches"]["visits"] = patch
    write_payload(path, payload)
    with pytest.raises(ValueError):
        codec.read_rank_state(path, base)


def test_corrupt_bytes_and_changed_decoded_state_rejected(tmp_path):
    original = state(False)
    path = tmp_path / codec.rank_filename(0)
    codec.write_rank_state(original, path)
    payload = codec._read(path)
    payload["state"]["statistics"]["motion_avg_survival_time"][0] += 1
    write_payload(path, payload)
    with pytest.raises(ValueError, match="checksum"):
        codec.read_rank_state(path)
    raw = bytearray(path.read_bytes())
    raw[-5] ^= 1
    path.write_bytes(raw)
    with pytest.raises(ValueError, match="Invalid compressed sampling"):
        codec.read_rank_state(path)


def test_direct_equality_and_digest_preserve_float_bits_and_container_types():
    nan1 = struct.unpack("!d", bytes.fromhex("7ff8000000000001"))[0]
    nan2 = struct.unpack("!d", bytes.fromhex("7ff8000000000002"))[0]
    codec.assert_state_equal({"x": nan1}, {"x": nan1})
    for left, right in [(nan1, nan2), (0., -0.), ([1], (1,)), (True, 1),
                        (torch.ones(2), torch.ones(2, dtype=torch.float64)),
                        (torch.ones(2), torch.ones(1, 2))]:
        with pytest.raises(ValueError):
            codec.assert_state_equal(left, right)
        assert codec.state_digest(left) != codec.state_digest(right)
    assert codec.state_digest({"b": 1, "a": 2}) == codec.state_digest({"a": 2, "b": 1})


def test_reject_wrong_counter_schema_and_non_native_base(tmp_path):
    original = state()
    base = codec.make_native_base(original)
    original["native"]["visits"] = torch.ones(3, 3)
    with pytest.raises(ValueError, match="one-dimensional"):
        codec.make_native_base(original)
    original["native"]["visits"] = torch.ones(9, dtype=torch.float64)
    with pytest.raises(ValueError, match="float32"):
        codec.make_native_base(original)
    with pytest.raises(ValueError, match="must not reference"):
        codec.write_rank_state(state(False), tmp_path / "rank.pt.gz", base)


def test_noncontiguous_tensors_and_scalar_bit_patterns(tmp_path):
    original = state(False)
    original["extra"] = (torch.arange(10).reshape(2, 5).t(), torch.tensor(-0.), torch.empty(0))
    path = tmp_path / codec.rank_filename(0)
    codec.write_rank_state(original, path)
    codec.assert_state_equal(original, codec.read_rank_state(path))


def test_standalone_module_and_opaque_non_native_state(tmp_path):
    spec = importlib.util.spec_from_file_location("standalone_sampling_codec", codec.__file__)
    standalone = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(standalone)
    original = {"rank": 0, "saved": True, "tensor": torch.tensor([1, 2])}
    assert standalone.make_native_base(original) is None
    path = tmp_path / standalone.rank_filename(0)
    standalone.write_rank_state(original, path)
    standalone.assert_state_equal(original, standalone.read_rank_state(path))
    path.write_bytes(path.read_bytes()[:-8])
    with pytest.raises(ValueError, match="Invalid compressed sampling"):
        standalone.read_rank_state(path)


def test_corrupt_base_shape_dtype_and_fields(tmp_path):
    original = state()
    path = tmp_path / codec.BASE_FILENAME
    base = codec.make_native_base(original)
    for alter in (lambda value: value.update(visits=value["visits"].double()),
                  lambda value: value.update(failures=torch.ones(8)),
                  lambda value: value.update(extra="unexpected")):
        bad = copy.deepcopy(base)
        alter(bad)
        write_payload(path, bad)
        with pytest.raises(ValueError):
            codec.read_native_base(path)
