"""Lossless, CPU-only sampling snapshots with a shared native-counter baseline.

Each checkpoint is self-contained: no file depends on an earlier checkpoint.
The transaction owner publishes these files only after all writers succeed.
"""

import copy
import gzip
import hashlib
import io
import os
import struct

import torch

BASE_FILENAME = "native_base.pt.gz"
_BASE_FORMAT = "gmt-native-base-v2"
_RANK_FORMAT = "gmt-sampling-rank-v2"
_COUNTERS = ("visits", "failures")


def rank_filename(rank):
    if type(rank) is not int or rank < 0:
        raise ValueError("Sampling rank must be a nonnegative integer")
    return f"rank_{rank:05d}.pt.gz"


def _tensor_bytes(value):
    if value.device.type != "cpu" or value.layout != torch.strided or value.is_quantized:
        raise ValueError("Sampling codec requires ordinary CPU tensors")
    return value.detach().resolve_conj().resolve_neg().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def _digest(value):
    """Hash logical values, preserving floating-point bits, dtype and shape."""
    digest = hashlib.sha256()

    def put(data):
        digest.update(struct.pack("!Q", len(data)))
        digest.update(data)

    def visit(item):
        if isinstance(item, torch.Tensor):
            put(b"tensor")
            put(str(item.dtype).encode())
            visit(tuple(item.shape))
            put(_tensor_bytes(item))
        elif type(item) is dict:
            put(b"dict")
            put(str(len(item)).encode())
            for key in sorted(item, key=lambda key: (type(key).__name__, repr(key))):
                if type(key) not in (str, int):
                    raise ValueError("Sampling dictionary keys must be strings or integers")
                visit(key)
                visit(item[key])
        elif type(item) in (list, tuple):
            put(type(item).__name__.encode())
            put(str(len(item)).encode())
            for entry in item:
                visit(entry)
        elif type(item) is float:
            put(b"float")
            put(struct.pack("!d", item))
        elif type(item) in (str, bytes, int, bool) or item is None:
            put(type(item).__name__.encode())
            put(item if type(item) is bytes else str(item).encode())
        else:
            raise ValueError(f"Unsupported sampling value type: {type(item).__name__}")

    visit(value)
    return digest.hexdigest()


def state_digest(state):
    """Return the stable SHA256 of all logical fields, retaining exact bits."""
    return _digest(state)


def assert_state_equal(left, right, _path="state"):
    """Require equal nested fields and exact tensor/Python-float bit patterns."""
    if isinstance(left, torch.Tensor) or isinstance(right, torch.Tensor):
        if not isinstance(left, torch.Tensor) or not isinstance(right, torch.Tensor):
            raise ValueError(f"{_path}: tensor type differs")
        if left.dtype != right.dtype or left.shape != right.shape or _tensor_bytes(left) != _tensor_bytes(right):
            raise ValueError(f"{_path}: tensor dtype, shape or bits differ")
        return
    if type(left) is not type(right):
        raise ValueError(f"{_path}: value type differs")
    if type(left) is dict:
        if left.keys() != right.keys():
            raise ValueError(f"{_path}: dictionary fields differ")
        for key in left:
            assert_state_equal(left[key], right[key], f"{_path}.{key}")
    elif type(left) in (list, tuple):
        if len(left) != len(right):
            raise ValueError(f"{_path}: sequence length differs")
        for index, (a, b) in enumerate(zip(left, right, strict=True)):
            assert_state_equal(a, b, f"{_path}[{index}]")
    elif type(left) is float:
        if struct.pack("!d", left) != struct.pack("!d", right):
            raise ValueError(f"{_path}: float bits differ")
    elif type(left) in (str, bytes, int, bool) or left is None:
        if left != right:
            raise ValueError(f"{_path}: value differs")
    else:
        raise ValueError(f"{_path}: unsupported value type")


def _fields(value, expected, context):
    if type(value) is not dict or set(value) != set(expected):
        raise ValueError(f"Invalid {context} fields")


def _counter(value, context):
    if not isinstance(value, torch.Tensor) or value.dtype != torch.float32 or value.ndim != 1:
        raise ValueError(f"{context} must be a one-dimensional float32 tensor")
    _tensor_bytes(value)


def _configuration(native):
    configuration = native.get("configuration")
    if native.get("format") != "s0-native-v1" or type(configuration) is not dict:
        raise ValueError("Invalid native sampler format/configuration")
    return {key: value for key, value in configuration.items() if key != "rank"}


def _validate_state(state):
    if type(state) is not dict or state.get("format") not in (None, "ragged-v1", "native-ragged-v1"):
        raise ValueError("Unsupported sampling state format")
    rank_filename(state.get("rank"))
    if "contract" in state and type(state["contract"]) is not dict:
        raise ValueError("Sampling state has an invalid pool contract")
    native = state.get("native")
    if state.get("format") == "native-ragged-v1":
        if type(native) is not dict:
            raise ValueError("Native sampling state lacks native fields")
        _configuration(native)
        for name in _COUNTERS:
            _counter(native.get(name), name)
        if native["visits"].shape != native["failures"].shape:
            raise ValueError("Native counter shapes differ")
        if type(native["configuration"].get("rank")) is not int or native["configuration"]["rank"] != state["rank"]:
            raise ValueError("Native configuration rank differs")
    elif native is not None:
        raise ValueError("Non-native sampling state contains native fields")
    _digest(state)  # Reject unsafe/unsupported nested objects before writing.


def make_native_base(state):
    """Extract rank zero's native arrays; return None for coverage/ragged pools."""
    _validate_state(state)
    if state.get("format") != "native-ragged-v1":
        return None
    native = state["native"]
    base = {"format": _BASE_FORMAT, "configuration": copy.deepcopy(_configuration(native)),
            **{name: native[name].detach().clone().contiguous() for name in _COUNTERS}}
    base["sha256"] = _digest(base)
    return base


def _validate_base(base):
    _fields(base, ("format", "configuration", "visits", "failures", "sha256"), "native baseline")
    if base["format"] != _BASE_FORMAT or type(base["configuration"]) is not dict:
        raise ValueError("Invalid native baseline format/configuration")
    for name in _COUNTERS:
        _counter(base[name], f"baseline {name}")
    if base["visits"].shape != base["failures"].shape:
        raise ValueError("Native baseline counter shapes differ")
    if base["sha256"] != _digest({key: value for key, value in base.items() if key != "sha256"}):
        raise ValueError("Native baseline checksum differs")


def _write(payload, path):
    # The caller owns staging/atomic publication. Flush the gzip trailer before
    # fsync so the transaction never commits a file without its CRC/footer.
    with open(path, "wb") as stream:
        with gzip.GzipFile(filename="", fileobj=stream, mode="wb", compresslevel=1, mtime=0) as compressed:
            torch.save(payload, compressed)
        stream.flush()
        os.fsync(stream.fileno())


def _read(path):
    try:
        with gzip.open(path, "rb") as compressed:
            data = compressed.read()  # Validate the gzip CRC, including its tail.
        return torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    except Exception as error:
        raise ValueError(f"Invalid compressed sampling file {path}: {error}") from error


def write_native_base(base, path):
    _validate_base(base)
    _write(base, path)


def read_native_base(path):
    base = _read(path)
    _validate_base(base)
    return base


def write_rank_state(state, path, base=None):
    _validate_state(state)
    payload = {"format": _RANK_FORMAT, "state": state, "base_sha256": None, "patches": {},
               "state_sha256": _digest(state)}
    if state.get("format") == "native-ragged-v1":
        _validate_base(base)
        assert_state_equal(_configuration(state["native"]), base["configuration"])
        native = state["native"].copy()
        payload["state"] = {**state, "native": native}
        payload["base_sha256"] = base["sha256"]
        for name in _COUNTERS:
            value = native.pop(name).detach().contiguous()
            reference = base[name]
            if value.shape != reference.shape:
                raise ValueError("Rank and native baseline counter shapes differ")
            indices = (value.view(torch.int32) != reference.view(torch.int32)).nonzero().flatten()
            # Store original values, never a floating-point subtraction delta.
            payload["patches"][name] = {"indices": indices.to(torch.int64), "values": value[indices].clone()}
    elif base is not None:
        raise ValueError("Non-native sampling state must not reference a native baseline")
    _write(payload, path)


def read_rank_state(path, base=None):
    payload = _read(path)
    _fields(payload, ("format", "state", "base_sha256", "patches", "state_sha256"), "sampling rank")
    if payload["format"] != _RANK_FORMAT or type(payload["state"]) is not dict:
        raise ValueError("Invalid sampling rank format/state")
    state = payload["state"]
    if state.get("format") == "native-ragged-v1":
        _validate_base(base)
        if payload["base_sha256"] != base["sha256"]:
            raise ValueError("Sampling rank references a different native baseline")
        if type(state.get("native")) is not dict or any(name in state["native"] for name in _COUNTERS):
            raise ValueError("Invalid patched native state")
        assert_state_equal(_configuration(state["native"]), base["configuration"])
        _fields(payload["patches"], _COUNTERS, "native patches")
        for name in _COUNTERS:
            patch = payload["patches"][name]
            _fields(patch, ("indices", "values"), f"{name} patch")
            indices, values = patch["indices"], patch["values"]
            if not isinstance(indices, torch.Tensor) or indices.dtype != torch.int64 or indices.ndim != 1:
                raise ValueError("Patch indices must be a one-dimensional int64 tensor")
            _tensor_bytes(indices)
            _counter(values, "Patch values")
            if indices.numel() != values.numel():
                raise ValueError("Patch index/value lengths differ")
            if indices.numel() and (indices[0] < 0 or indices[-1] >= base[name].numel()
                                  or (indices[1:] <= indices[:-1]).any()):
                raise ValueError("Patch indices must be strictly increasing and within baseline bounds")
            restored = base[name].clone()
            restored[indices] = values
            state["native"][name] = restored
    elif base is not None or payload["base_sha256"] is not None or payload["patches"] != {}:
        raise ValueError("Non-native sampling state references native data")
    _validate_state(state)
    if payload["state_sha256"] != _digest(state):
        raise ValueError("Decoded sampling state checksum differs")
    return state
