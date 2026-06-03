# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause
"""ONNX 部署元数据：写入 ``metadata_props``（与 ``attach_onnx_metadata`` 键名一致）。"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import onnx


def list_to_csv_str(arr, *, decimals: int = 3, delimiter: str = ",") -> str:
    fmt = f"{{:.{decimals}f}}"
    return delimiter.join(
        fmt.format(x) if isinstance(x, (int, float)) else str(x) for x in arr
    )


def attach_onnx_metadata_dict(
    onnx_dir: str,
    filename: str,
    metadata: dict[str, Any],
) -> str:
    onnx_path = os.path.join(onnx_dir, filename)
    if not os.path.isfile(onnx_path):
        raise FileNotFoundError(f"ONNX 不存在，无法写入 metadata: {onnx_path}")

    model = onnx.load(onnx_path)
    while len(model.metadata_props) > 0:
        del model.metadata_props[0]
    for key, value in metadata.items():
        entry = onnx.StringStringEntryProto()
        entry.key = key
        entry.value = list_to_csv_str(value) if isinstance(value, list) else str(value)
        model.metadata_props.append(entry)
    onnx.save(model, onnx_path)
    return onnx_path


def _pattern_match(pattern: str, joint_name: str) -> bool:
    return re.fullmatch(pattern, joint_name) is not None


def _resolve_pattern_dict(
    joint_names: list[str],
    pattern_dict: dict[str, float],
    *,
    default_unmatched: float | None = None,
) -> list[float]:
    out: list[float] = []
    for name in joint_names:
        matched = None
        for pattern, value in pattern_dict.items():
            if _pattern_match(pattern, name):
                matched = float(value)
                break
        if matched is None:
            if default_unmatched is None:
                raise KeyError(f"关节 {name!r} 未匹配到配置项，patterns={list(pattern_dict)}")
            matched = float(default_unmatched)
        out.append(matched)
    return out


def _extract_robot_init_joint_pos(env_text: str) -> dict[str, float]:
    m = re.search(
        r"^\s{4}init_state:\s*\n(?:.*?\n)*?^\s{6}joint_pos:\s*\n((?:\s{8}.+:\s*[-\d.eE+]+\s*\n)+)",
        env_text,
        re.MULTILINE,
    )
    if not m:
        return {}
    mapping: dict[str, float] = {}
    for ln in m.group(1).splitlines():
        kv = re.match(r"^\s{8}([^:]+):\s*([-\d.eE+]+)\s*$", ln)
        if kv:
            mapping[kv.group(1).strip()] = float(kv.group(2))
    return mapping


def _extract_joint_pos_action_scale(env_text: str) -> dict[str, float]:
    m = re.search(
        r"^\s{2}joint_pos:\s*\n(?:.*?\n)*?^\s{4}scale:\s*\n((?:\s{6}.+:\s*[\d.eE+]+\s*\n)+)",
        env_text,
        re.MULTILINE,
    )
    if not m:
        return {}
    mapping: dict[str, float] = {}
    for ln in m.group(1).splitlines():
        kv = re.match(r"^\s{6}([^:]+):\s*([\d.eE+]+)\s*$", ln)
        if kv:
            mapping[kv.group(1).strip()] = float(kv.group(2))
    return mapping


def _parse_robot_actuator_pd(env_text: str, joint_names: list[str], field: str) -> list[float]:
    block_m = re.search(r"^\s{4}actuators:\n(.*?)(?=^\s{4}\w|\Z)", env_text, re.MULTILINE | re.DOTALL)
    if not block_m:
        return []

    per_joint: dict[str, float] = {}
    group_rx = re.compile(r"^\s{6}(\w+):\s*\n(.*?)(?=^\s{6}\w|\Z)", re.MULTILINE | re.DOTALL)
    for group_m in group_rx.finditer(block_m.group(1)):
        sub = group_m.group(2)
        expr_m = re.search(r"^\s{8}joint_names_expr:\s*\n((?:\s{8}-\s+.+\n)+)", sub, re.MULTILINE)
        if not expr_m:
            continue
        joint_exprs = [
            ln.strip()[2:].strip()
            for ln in expr_m.group(1).splitlines()
            if ln.strip().startswith("-")
        ]

        field_map: dict[str, float] = {}
        scalar_m = re.search(rf"^\s{{8}}{field}:\s*([\d.eE+-]+)\s*$", sub, re.MULTILINE)
        if scalar_m:
            field_map["__scalar__"] = float(scalar_m.group(1))
        else:
            block_field_m = re.search(
                rf"^\s{{8}}{field}:\s*\n((?:\s{{10}}.+:\s*[\d.eE+-]+\s*\n)+)", sub, re.MULTILINE
            )
            if block_field_m:
                for ln in block_field_m.group(1).splitlines():
                    kv = re.match(r"^\s{10}([^:]+):\s*([\d.eE+-]+)\s*$", ln)
                    if kv:
                        field_map[kv.group(1).strip()] = float(kv.group(2))

        if not field_map:
            continue

        for jname in joint_names:
            if jname in per_joint:
                continue
            if not any(_pattern_match(expr, jname) for expr in joint_exprs):
                continue
            if "__scalar__" in field_map:
                per_joint[jname] = field_map["__scalar__"]
            else:
                for pat, val in field_map.items():
                    if _pattern_match(pat, jname):
                        per_joint[jname] = val
                        break

    return [per_joint[name] for name in joint_names]


def _parse_policy_observation_names(env_text: str) -> list[str]:
    lines = env_text.splitlines()
    idx = -1
    for i, line in enumerate(lines):
        if re.match(r"^\s{0,2}observations:\s*$", line):
            idx = i
            break
    if idx < 0:
        return []
    pol_idx = -1
    for i in range(idx, len(lines)):
        if re.match(r"^\s{2}policy:\s*$", lines[i]):
            pol_idx = i
            break
    if pol_idx < 0:
        return []

    skip_keys = frozenset(
        {"concatenate_terms", "concatenate_dim", "enable_corruption", "history_length", "flatten_history_dim"}
    )
    names: list[str] = []
    for i in range(pol_idx + 1, len(lines)):
        line = lines[i]
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        if indent <= 2 and i > pol_idx + 1:
            break
        m = re.match(r"^\s{4}(\w+):\s*$", line)
        if m and indent == 4 and m.group(1) not in skip_keys:
            names.append(m.group(1))
    return names


def _parse_motion_command_fields(env_text: str) -> tuple[str | None, list[str]]:
    lines = env_text.splitlines()
    motion_idx = -1
    for i, line in enumerate(lines):
        if re.match(r"^\s{4}motion:\s*$", line) and i > 0 and "commands" in lines[max(0, i - 5) : i]:
            motion_idx = i
            break
    if motion_idx < 0:
        return None, []

    anchor: str | None = None
    body_names: list[str] = []
    for i in range(motion_idx + 1, len(lines)):
        line = lines[i]
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        if indent <= 4 and i > motion_idx + 1:
            break
        m = re.match(r"^\s{6}anchor_body_name:\s*(.+)$", line)
        if m:
            anchor = m.group(1).strip()
        if re.match(r"^\s{6}body_names:\s*$", line):
            j = i + 1
            while j < len(lines):
                bl = lines[j]
                if not bl.strip():
                    j += 1
                    continue
                bi = len(bl) - len(bl.lstrip(" "))
                if bi <= indent:
                    break
                bm = re.match(r"^\s*-\s+(.+)$", bl)
                if bm and bi >= indent:
                    body_names.append(bm.group(1).strip())
                j += 1
    return anchor, body_names


def load_joint_names_file(path: str | Path) -> list[str]:
    text = Path(path).read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"关节名文件为空: {path}")
    if "\n" in text:
        return [ln.strip() for ln in text.splitlines() if ln.strip()]
    return [x.strip() for x in text.split(",") if x.strip()]


def read_joint_names_from_onnx(onnx_path: str | Path) -> list[str]:
    model = onnx.load(str(onnx_path))
    for prop in model.metadata_props:
        if prop.key == "joint_names":
            return [x.strip() for x in prop.value.split(",") if x.strip()]
    raise KeyError(f"ONNX 无 joint_names metadata: {onnx_path}")


def find_env_yaml_near_checkpoint(checkpoint_path: str | Path) -> Path | None:
    ckpt = Path(checkpoint_path).resolve()
    for parent in (ckpt.parent, ckpt.parent.parent):
        candidate = parent / "params" / "env.yaml"
        if candidate.is_file():
            return candidate
    return None


def load_deploy_metadata_from_env_yaml(
    env_yaml_path: str | Path,
    *,
    joint_names: list[str],
    run_path: str = "none",
) -> dict[str, Any]:
    path = Path(env_yaml_path)
    if not path.is_file():
        raise FileNotFoundError(f"env.yaml 不存在: {path}")

    text = path.read_text(encoding="utf-8")
    text = re.sub(r"!!python/tuple\s*", "", text)
    text = re.sub(r"!!python/object/apply:[^\s]+\s*", "", text)

    joints = list(joint_names)
    joint_pos_map = _extract_robot_init_joint_pos(text)
    scale_map = _extract_joint_pos_action_scale(text)

    stiffness = _parse_robot_actuator_pd(text, joints, "stiffness")
    damping = _parse_robot_actuator_pd(text, joints, "damping")
    if not stiffness or not damping:
        raise ValueError(f"无法从 {path} 解析 actuators stiffness/damping")

    metadata: dict[str, Any] = {
        "run_path": run_path,
        "joint_names": joints,
        "joint_stiffness": stiffness,
        "joint_damping": damping,
        "default_joint_pos": _resolve_pattern_dict(joints, joint_pos_map, default_unmatched=0.0),
        "action_scale": _resolve_pattern_dict(joints, scale_map),
        "command_names": ["motion"],
        "observation_names": _parse_policy_observation_names(text),
    }
    anchor_body, body_names = _parse_motion_command_fields(text)
    if anchor_body:
        metadata["anchor_body_name"] = anchor_body
    if body_names:
        metadata["body_names"] = body_names
    return metadata


def print_deploy_joint_metadata(metadata: dict[str, Any], joint_source: str) -> None:
    names = metadata.get("joint_names", [])
    dpos = metadata.get("default_joint_pos", [])
    stiff = metadata.get("joint_stiffness", [])
    damp = metadata.get("joint_damping", [])
    scale = metadata.get("action_scale", [])
    n = len(names)
    print(f"[export] 部署关节顺序（来源: {joint_source}），共 {n} 个，与策略 action 下标对齐:")
    for i, name in enumerate(names):
        parts = [f"[{i:2d}] {name}"]
        if i < len(dpos):
            parts.append(f"default_pos={dpos[i]:.4f}")
        if i < len(stiff):
            parts.append(f"stiff={stiff[i]:.3f}")
        if i < len(damp):
            parts.append(f"damp={damp[i]:.3f}")
        if i < len(scale):
            parts.append(f"action_scale={scale[i]:.4f}")
        print("  " + "  ".join(parts))


def attach_sonic_decoder_metadata(
    onnx_dir: str,
    decoder_filename: str,
    *,
    env_yaml: str | Path | None = None,
    checkpoint_path: str | Path | None = None,
    run_path: str = "none",
    joint_names: list[str],
) -> tuple[str, dict[str, Any], str]:
    env_path = Path(env_yaml) if env_yaml else None
    if env_path is None and checkpoint_path is not None:
        env_path = find_env_yaml_near_checkpoint(checkpoint_path)
    if env_path is None or not env_path.is_file():
        raise FileNotFoundError(
            "未找到 params/env.yaml。请用 --env-yaml 指定，或保证 checkpoint 位于含 params/env.yaml 的 run 目录下。"
        )
    metadata = load_deploy_metadata_from_env_yaml(env_path, joint_names=joint_names, run_path=run_path)
    onnx_path = attach_onnx_metadata_dict(onnx_dir, decoder_filename, metadata)
    return onnx_path, metadata, "joint_names 参数"
