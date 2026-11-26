#!/usr/bin/env python3
# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause
"""离线导出 Sonic 策略 ONNX（无需启动 Isaac Sim / 仿真环境）。

从 checkpoint 恢复 ``SonicRobotMotionActorCritic`` 权重，写出分段 ONNX：
  - gmt_encoder.onnx              cmd_flat → motion_token
  - gmt_motion_ref_decoder.onnx   motion_token → cmd_recon（L_recon 可视化 / 去噪检查）
  - gmt_decoder.onnx              proprio_flat + motion_token → actions

观测归一化未写入子图；部署时需与训练相同的 normalizer 后再切片（若 ``empirical_normalization=True``）。

示例::

  python scripts/rsl_rl/export_sonic_onnx.py \\
    --checkpoint logs/rsl_rl/a3u_flat_sonic/2026-xx-xx_xx-xx-xx/model_30000.pt

  python scripts/rsl_rl/export_sonic_onnx.py \\
    --experiment-name a3u_flat_sonic --load-run 2026-xx-xx_xx-xx-xx --checkpoint model_30000.pt

  python scripts/rsl_rl/export_sonic_onnx.py \\
    --task Tracking-Flat-A3U-Sonic-v0 \\
    --checkpoint logs/rsl_rl/a3u_flat_sonic/.../model_30000.pt
"""

from __future__ import annotations

import argparse
import ast
import os
import re
import sys
import types
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _bootstrap

_bootstrap.setup()
_REPO_ROOT = _bootstrap._REPO_ROOT
_PKG_ROOT = _REPO_ROOT / "source" / "whole_body_tracking"
_PKG_INNER = _PKG_ROOT / "whole_body_tracking"


def _install_minimal_package_stubs() -> None:
    """注册最小 ``whole_body_tracking`` 包桩，避免执行 ``__init__.py`` 中的 ``tasks`` 导入。"""
    if "whole_body_tracking" in sys.modules:
        return
    wbt = types.ModuleType("whole_body_tracking")
    wbt.__path__ = [str(_PKG_INNER)]
    sys.modules["whole_body_tracking"] = wbt


_install_minimal_package_stubs()

from whole_body_tracking.rsl_rl.exporter import (
    export_sonic_policy_onnx_segments,
    sonic_gated_mlp_out_features,
    sonic_state_dict_actor_num_actions,
    sonic_state_dict_mlp_in_features,
)
from whole_body_tracking.rsl_rl.modules.sonic_robot_motion_actor_critic import SonicRobotMotionActorCritic
from whole_body_tracking.utils.onnx_deploy_metadata import (
    attach_sonic_decoder_metadata,
    find_env_yaml_near_checkpoint,
    load_joint_names_file,
    print_deploy_joint_metadata,
    read_joint_names_from_onnx,
)

DEFAULT_TASK_NAME = "Tracking-Flat-A3U-Sonic-v0"

_SONIC_POLICY_CFG_KEYS = (
    "init_noise_std",
    "actor_hidden_dims",
    "robot_encoder_hidden_dims",
    "motion_ref_decoder_hidden_dims",
    "critic_hidden_dims",
    "activation",
    "proprio_dim",
    "history_length",
    "cmd_per_frame_dim",
    "cmd_window_len",
    "token_dim",
    "fsq_num_levels",
    "diag_std_min",
    "diag_std_max",
    "history_encoder_type",
    "history_emb_dim",
    "history_cnn_kernel_size",
    "history_cnn_filter_size",
    "history_cnn_stride_size",
    "noise_std_type",
)


def _build_task_registry() -> dict[str, str]:
    """从 ``tasks/tracking/config/*/`` 的 gym.register 解析 task → agent cfg entry（无需启动仿真）。"""
    registry: dict[str, str] = {}
    config_root = _PKG_INNER / "tasks" / "tracking" / "config"
    if not config_root.is_dir():
        return registry
    pattern = re.compile(r'id="([^"]+)".*?rsl_rl_ppo_cfg:(\w+)', re.DOTALL)
    for init_path in sorted(config_root.glob("*/__init__.py")):
        agents_mod = (
            f"whole_body_tracking.tasks.tracking.config.{init_path.parent.name}.agents.rsl_rl_ppo_cfg"
        )
        text = init_path.read_text(encoding="utf-8")
        for match in pattern.finditer(text):
            task_id, cls_name = match.group(1), match.group(2)
            registry[task_id] = f"{agents_mod}:{cls_name}"
    return registry


def _resolve_agent_cfg_entry(task: str | None, agent_cfg: str | None) -> str:
    if task is not None and agent_cfg is not None:
        print("[export] 同时指定 --task 与 --agent-cfg，优先使用 --task。")
    if task is not None:
        registry = _build_task_registry()
        if task not in registry:
            known = "\n  ".join(sorted(registry))
            raise ValueError(
                f"未知 task: {task!r}。请用 --list-tasks 查看已注册任务，或改用 --agent-cfg module:Class。\n"
                f"已解析任务（{len(registry)} 个）:\n  {known}"
            )
        return registry[task]
    if agent_cfg is not None:
        return agent_cfg
    registry = _build_task_registry()
    if DEFAULT_TASK_NAME in registry:
        print(f"[export] 未指定 --task/--agent-cfg，默认 task={DEFAULT_TASK_NAME!r}")
        return registry[DEFAULT_TASK_NAME]
    raise ValueError("请指定 --task 或 --agent-cfg。")


_SONIC_POLICY_CLASS_NAMES = frozenset(
    {"RslRlPpoSonicRobotMotionActorCriticCfg", "SonicRobotMotionActorCritic"}
)


def _eval_cfg_ast(node: ast.AST | None, env: dict[str, Any]) -> Any:
    """在 agent cfg .py 内做安全字面量求值（不 import isaaclab / isaaclab_rl）。"""
    if node is None:
        return None
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        if node.id in env:
            return env[node.id]
        raise ValueError(f"配置解析遇到未定义名称: {node.id}")
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_eval_cfg_ast(node.operand, env)
    if isinstance(node, ast.List):
        return [_eval_cfg_ast(x, env) for x in node.elts]
    if isinstance(node, ast.Tuple):
        return tuple(_eval_cfg_ast(x, env) for x in node.elts)
    if isinstance(node, ast.Dict):
        out: dict[Any, Any] = {}
        for key_node, val_node in zip(node.keys, node.values, strict=True):
            if key_node is None:
                raise ValueError("配置解析不支持 dict 解包语法")
            out[_eval_cfg_ast(key_node, env)] = _eval_cfg_ast(val_node, env)
        return out
    if isinstance(node, ast.Call):
        kwargs: dict[str, Any] = {}
        for kw in node.keywords:
            if kw.arg is None:
                spread = _eval_cfg_ast(kw.value, env)
                if not isinstance(spread, dict):
                    raise ValueError("配置解析：** 展开项须为 dict 字面量")
                kwargs.update(spread)
            else:
                kwargs[kw.arg] = _eval_cfg_ast(kw.value, env)
        func_name = node.func.id if isinstance(node.func, ast.Name) else None
        if func_name == "dict":
            return kwargs
        if func_name in _SONIC_POLICY_CLASS_NAMES:
            kwargs.setdefault("class_name", "SonicRobotMotionActorCritic")
        return types.SimpleNamespace(**kwargs)
    raise ValueError(f"配置解析不支持的 AST 节点: {type(node).__name__}")


def _merge_cfg_class_fields(class_name: str, classes: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if class_name not in classes:
        raise KeyError(f"配置类 {class_name!r} 不在 agent cfg 文件中")
    meta = classes[class_name]
    merged: dict[str, Any] = {}
    for base in meta["bases"]:
        if base in classes:
            merged.update(_merge_cfg_class_fields(base, classes))
    merged.update(meta["fields"])
    return merged


def _parse_runner_cfg_py(cfg_path: Path, class_name: str) -> types.SimpleNamespace:
    """AST 解析 ``@configclass`` runner 配置，避免 ``exec_module`` 拉起 Isaac Sim。"""
    tree = ast.parse(cfg_path.read_text(encoding="utf-8"))
    env: dict[str, Any] = {}
    classes: dict[str, dict[str, Any]] = {}

    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    env[target.id] = _eval_cfg_ast(node.value, env)
        elif isinstance(node, ast.ClassDef):
            fields: dict[str, Any] = {}
            bases = [b.id for b in node.bases if isinstance(b, ast.Name)]
            for stmt in node.body:
                if isinstance(stmt, ast.Assign):
                    for target in stmt.targets:
                        if isinstance(target, ast.Name):
                            fields[target.id] = _eval_cfg_ast(stmt.value, env)
            classes[node.name] = {"bases": bases, "fields": fields}

    merged = _merge_cfg_class_fields(class_name, classes)
    policy = merged.get("policy")
    if policy is None:
        raise ValueError(f"{class_name} 中未找到 policy 字段")
    return types.SimpleNamespace(
        policy=policy,
        empirical_normalization=bool(merged.get("empirical_normalization", False)),
    )


def _load_cfg_from_entry(entry: str) -> Any:
    if ":" not in entry:
        raise ValueError(f"--agent-cfg 须为 module:ClassName，收到: {entry!r}")
    module_name, class_name = entry.rsplit(":", 1)
    if module_name.startswith("whole_body_tracking."):
        rel_py = module_name.replace("whole_body_tracking.", "").replace(".", "/") + ".py"
        cfg_path = _PKG_INNER / rel_py
        if cfg_path.is_file():
            return _parse_runner_cfg_py(cfg_path, class_name)
    raise ValueError(
        f"无法离线解析 agent cfg: {entry!r}。"
        "请使用本仓库 tasks 下的 rsl_rl_ppo_cfg.py，或通过 --task 指定已注册任务。"
    )


def _resolve_checkpoint_path(
    checkpoint: str | None,
    log_root: str,
    experiment_name: str | None,
    load_run: str | None,
    checkpoint_pattern: str | None,
) -> str:
    from whole_body_tracking.utils.checkpoint_paths import model_path, checkpoint_candidates
    if checkpoint:
        path = str(model_path(os.path.abspath(checkpoint)))
        if not os.path.isfile(path):
            raise FileNotFoundError(f"checkpoint 不存在: {path}")
        return path

    if not experiment_name or not load_run:
        raise ValueError("请指定 --checkpoint，或同时指定 --experiment-name 与 --load-run。")

    run_dir = os.path.join(log_root, "rsl_rl", experiment_name, load_run)
    if not os.path.isdir(run_dir):
        raise FileNotFoundError(f"训练 run 目录不存在: {run_dir}")

    pattern = checkpoint_pattern or "model_*.pt"
    regex = re.compile("^" + pattern.replace(".", r"\.").replace("*", ".*") + "$")
    candidates = [str(p) for p in checkpoint_candidates(run_dir) if regex.match(p.name)]
    if not candidates:
        raise FileNotFoundError(f"在 {run_dir} 下未找到匹配 {pattern!r} 的 checkpoint。")
    return max(candidates, key=os.path.getmtime)


def _infer_sonic_dims(state_dict: dict[str, torch.Tensor], policy_cfg: Any) -> tuple[int, int, int]:
    """从权重推断 num_actor_obs / num_critic_obs / num_actions。"""
    cmd_flat = sonic_state_dict_mlp_in_features(state_dict, "robot_encoder")
    num_actions = sonic_state_dict_actor_num_actions(state_dict)
    num_critic_obs = int(state_dict["critic.0.weight"].shape[1])

    proprio_dim = int(policy_cfg.proprio_dim)
    history_length = int(policy_cfg.history_length)
    cmd_per_frame = int(policy_cfg.cmd_per_frame_dim)
    if cmd_flat % cmd_per_frame != 0:
        raise ValueError(
            f"cmd 展平维 {cmd_flat} 不能被 cmd_per_frame_dim={cmd_per_frame} 整除，"
            "请检查 --agent-cfg 与 checkpoint。"
        )
    cfg_window_len = int(policy_cfg.cmd_window_len)
    weight_window_len = cmd_flat // cmd_per_frame
    if cfg_window_len != weight_window_len:
        print(
            f"[export] 警告: policy_cfg.cmd_window_len={cfg_window_len} "
            f"与 checkpoint 推断 {weight_window_len} 不一致，以 checkpoint 为准。"
        )

    proprio_history_dim = proprio_dim * history_length
    num_actor_obs = proprio_history_dim + cmd_flat
    return num_actor_obs, num_critic_obs, num_actions


def _build_sonic_policy(
    runner_cfg: Any,
    state_dict: dict[str, torch.Tensor],
) -> SonicRobotMotionActorCritic:
    policy_cfg = runner_cfg.policy
    if getattr(policy_cfg, "class_name", None) != "SonicRobotMotionActorCritic":
        raise TypeError(
            f"agent cfg 的 policy.class_name={getattr(policy_cfg, 'class_name', None)!r}，"
            "本脚本仅支持 SonicRobotMotionActorCritic。"
        )

    num_actor_obs, num_critic_obs, num_actions = _infer_sonic_dims(state_dict, policy_cfg)

    has_motion_ref = any(k.startswith("motion_ref_decoder.") for k in state_dict)
    enable_recon = bool(getattr(policy_cfg, "enable_motion_reconstruction", True))
    if has_motion_ref != enable_recon:
        print(
            f"[export] 警告: cfg enable_motion_reconstruction={enable_recon}，"
            f"checkpoint 含 motion_ref_decoder={has_motion_ref}，以 checkpoint 为准。"
        )
        enable_recon = has_motion_ref

    kwargs: dict[str, Any] = {
        "num_actor_obs": num_actor_obs,
        "num_critic_obs": num_critic_obs,
        "num_actions": num_actions,
        "enable_motion_reconstruction": enable_recon,
    }
    for key in _SONIC_POLICY_CFG_KEYS:
        if hasattr(policy_cfg, key):
            kwargs[key] = getattr(policy_cfg, key)

    policy = SonicRobotMotionActorCritic(**kwargs)
    missing, unexpected = policy.load_state_dict(state_dict, strict=False)
    if missing:
        raise RuntimeError(f"加载 checkpoint 缺少权重: {missing[:8]}{'...' if len(missing) > 8 else ''}")
    if unexpected:
        raise RuntimeError(f"checkpoint 含多余权重: {unexpected[:8]}{'...' if len(unexpected) > 8 else ''}")
    policy.eval()
    if hasattr(policy, "clear_runtime_caches"):
        policy.clear_runtime_caches()
    return policy


def _joint_names_from_env_yaml(path: Path) -> list[str] | None:
    """Read action joints first; passive simulation joints are never ONNX outputs."""
    import yaml

    text = path.read_text(encoding="utf-8")
    # BaseLoader treats Python tags as plain data; no constructors are executed.
    config = yaml.load(text, Loader=yaml.BaseLoader)
    action = config.get("actions", {}).get("joint_pos", {}) if isinstance(config, dict) else {}
    names = action.get("joint_names")
    if isinstance(names, list) and action.get("preserve_order") == "true":
        if names and all(re.fullmatch(r"[A-Za-z0-9_]+", name) for name in names):
            return names
    match = re.search(r"^([ \t]*)joint_ordering:[ \t]*\n((?:\1[ \t]*-[^\n]*\n)+)", text, re.MULTILINE)
    if match is None:
        return None
    return [line.strip()[1:].strip().strip("\"'") for line in match[2].splitlines()]


def _task_joint_names(agent_entry: str) -> list[str] | None:
    # A3U explicitly fixes the simulator order. Read its source-of-truth literal
    # without importing Isaac Lab, which would require a running simulator.
    if ".config.a3u.agents." not in agent_entry:
        return None
    path = _PKG_INNER / "robots" / "a3u_names.py"
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "JOINT_ORDER" for target in node.targets
        ):
            return list(ast.literal_eval(node.value))
    raise ValueError(f"A3U robot configuration has no explicit JOINT_ORDER: {path}")


def _resolve_deploy_joint_names(args, checkpoint, checkpoint_path, agent_entry, num_actions):
    """Resolve action order from explicit metadata, the saved environment, or task."""
    names, source = None, None
    if args.joint_names_file:
        names = load_joint_names_file(args.joint_names_file)
        source = f"--joint-names-file {args.joint_names_file}"
    elif args.reference_onnx:
        names = read_joint_names_from_onnx(args.reference_onnx)
        source = f"--reference-onnx {args.reference_onnx}"
    else:
        for key in ("contract", "metadata"):
            metadata = checkpoint.get(key, {})
            if isinstance(metadata, dict) and metadata.get("joint_names"):
                names, source = metadata["joint_names"], f"checkpoint {key}.joint_names"
                break
        if names is None:
            env_path = Path(args.env_yaml) if args.env_yaml else find_env_yaml_near_checkpoint(checkpoint_path)
            if env_path is not None:
                names = _joint_names_from_env_yaml(env_path)
                if names is not None:
                    source = f"{env_path}: saved action order / joint_ordering"
        if names is None:
            names = _task_joint_names(agent_entry)
            source = f"task robot configuration ({agent_entry})"
    if names is None:
        raise ValueError(
            "无法确定实际关节顺序；请提供 --joint-names-file、--reference-onnx，或带 joint_ordering 的 --env-yaml。"
        )
    if not isinstance(names, (list, tuple)) or any(not isinstance(name, str) or not name for name in names):
        raise ValueError("joint_names must be a nonempty list of joint names")
    names = list(names)
    if len(names) != num_actions or len(set(names)) != len(names):
        raise ValueError(f"joint_names has {len(names)} entries for {num_actions} actions, or contains duplicates")
    return names, source


def main() -> None:
    parser = argparse.ArgumentParser(description="离线导出 Sonic 策略 ONNX（无需仿真）。")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="model_N 目录或 model_N.pt 路径（与 --experiment-name/--load-run 二选一）",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="ONNX 输出目录，默认 <checkpoint 所在目录>/exported",
    )
    parser.add_argument(
        "--log-root",
        type=str,
        default=None,
        help="日志根目录，默认 <repo>/logs",
    )
    parser.add_argument("--experiment-name", type=str, default=None, help="logs/rsl_rl/<name>/...")
    parser.add_argument("--load-run", type=str, default=None, help="run 子目录名")
    parser.add_argument(
        "--checkpoint-pattern",
        type=str,
        default=None,
        help="与 --load-run 联用时匹配 checkpoint 文件名，默认 model_*.pt（取最新）",
    )
    parser.add_argument(
        "--task",
        type=str,
        default=None,
        help="Gym 任务名（与 train/play 的 --task 一致），自动解析 rsl_rl agent 配置",
    )
    parser.add_argument(
        "--agent-cfg",
        type=str,
        default=None,
        help="显式 Runner 配置入口 module:Class；与 --task 二选一，同时指定时以 --task 为准",
    )
    parser.add_argument(
        "--list-tasks",
        action="store_true",
        help="列出可从 tasks/tracking/config 解析的任务名后退出",
    )
    parser.add_argument(
        "--cmd-encoder",
        type=str,
        default="gmt_encoder.onnx",
        help="命令编码器 ONNX 文件名",
    )
    parser.add_argument(
        "--motion-ref-decoder",
        type=str,
        default="gmt_motion_ref_decoder.onnx",
        help="运动参考解码器 ONNX 文件名（𝒟_r）",
    )
    parser.add_argument(
        "--proprio-decoder",
        type=str,
        default="gmt_decoder.onnx",
        help="本体+控制解码器 ONNX 文件名",
    )
    parser.add_argument("--verbose", action="store_true", help="打印 ONNX 导出详情")
    parser.add_argument(
        "--env-yaml",
        type=str,
        default=None,
        help="训练 run 的 params/env.yaml；默认从 checkpoint 所在 run 自动查找",
    )
    parser.add_argument(
        "--no-metadata",
        action="store_true",
        help="不写入 gmt_decoder.onnx 的部署元数据（default_joint_pos / stiffness / action_scale 等）",
    )
    parser.add_argument(
        "--joint-names-file",
        type=str,
        default=None,
        help="关节名列表（每行一个或逗号分隔），顺序须与 play 导出的 joint_names 一致",
    )
    parser.add_argument(
        "--reference-onnx",
        type=str,
        default=None,
        help="参考 ONNX（如 play 导出的 gmt_decoder.onnx），从中读取 joint_names 顺序",
    )
    args = parser.parse_args()

    if args.list_tasks:
        registry = _build_task_registry()
        print(f"共 {len(registry)} 个 task（来源: tasks/tracking/config/*/ __init__.py）:\n")
        for task_id, entry in sorted(registry.items()):
            print(f"  {task_id}")
            print(f"    -> {entry}\n")
        return

    agent_cfg_entry = _resolve_agent_cfg_entry(args.task, args.agent_cfg)

    log_root = os.path.abspath(args.log_root or os.path.join(_REPO_ROOT, "logs"))
    ckpt_path = _resolve_checkpoint_path(
        args.checkpoint,
        log_root,
        args.experiment_name,
        args.load_run,
        args.checkpoint_pattern,
    )
    from whole_body_tracking.utils.checkpoint_paths import run_directory
    out_dir = os.path.abspath(args.output_dir or str(run_directory(ckpt_path) / "exported"))

    print(f"[export] checkpoint: {ckpt_path}")
    print(f"[export] output dir:   {out_dir}")
    if args.task:
        print(f"[export] task:         {args.task}")
    print(f"[export] agent cfg:    {agent_cfg_entry}")

    runner_cfg = _load_cfg_from_entry(agent_cfg_entry)
    loaded = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if "model_state_dict" not in loaded:
        raise KeyError(f"checkpoint 缺少 model_state_dict: {ckpt_path}")
    state_dict = loaded["model_state_dict"]

    policy = _build_sonic_policy(runner_cfg, state_dict)
    num_actions = sonic_gated_mlp_out_features(policy.actor)
    print(
        f"[export] policy: num_actor_obs={policy.proprio_history_dim + policy.cmd_window_flat_dim}, "
        f"num_critic_obs={policy.num_critic_obs}, num_actions={num_actions}, "
        f"cmd_flat={policy.cmd_window_flat_dim}, token={policy.token_out_dim}, "
        f"motion_ref_decoder={'yes' if policy.motion_ref_decoder is not None else 'no'}"
    )

    if getattr(runner_cfg, "empirical_normalization", False) and "obs_norm_state_dict" in loaded:
        norm_path = os.path.join(out_dir, "obs_norm_state_dict.pt")
        os.makedirs(out_dir, exist_ok=True)
        torch.save(
            {
                "obs_norm_state_dict": loaded["obs_norm_state_dict"],
                "privileged_obs_norm_state_dict": loaded.get("privileged_obs_norm_state_dict"),
            },
            norm_path,
        )
        print(f"[export] 已保存观测归一化权重: {norm_path}（部署时需先 normalize 再切片）")

    export_sonic_policy_onnx_segments(
        policy,
        out_dir,
        normalizer=None,
        verbose=args.verbose,
        cmd_encoder_filename=args.cmd_encoder,
        proprio_decoder_filename=args.proprio_decoder,
        motion_ref_decoder_filename=args.motion_ref_decoder,
    )

    if not args.no_metadata:
        try:
            deploy_joint_names, joint_source = _resolve_deploy_joint_names(
                args, loaded, ckpt_path, agent_cfg_entry, num_actions
            )

            meta_path, metadata, _ = attach_sonic_decoder_metadata(
                out_dir,
                args.proprio_decoder,
                env_yaml=args.env_yaml,
                checkpoint_path=ckpt_path,
                run_path=ckpt_path,
                joint_names=deploy_joint_names,
            )
            print(f"[export] 已写入 ONNX 部署元数据 -> {meta_path}")
            print(
                "       (default_joint_pos, joint_stiffness, joint_damping, action_scale, joint_names；"
                "部署端从 gmt_decoder.onnx metadata_props 读取)"
            )
            print_deploy_joint_metadata(metadata, joint_source)
        except (FileNotFoundError, ValueError, KeyError) as exc:
            print(f"[export] 警告: 未写入 ONNX 元数据: {exc}")
            print("       可指定 --env-yaml，或用 --joint-names-file / --reference-onnx 覆盖关节顺序。")

    print(f"[export] 完成。文件目录: {out_dir}")
    for name in (args.cmd_encoder, args.motion_ref_decoder, args.proprio_decoder):
        fpath = os.path.join(out_dir, name)
        if os.path.isfile(fpath):
            print(f"  - {name}")
        elif name == args.motion_ref_decoder:
            print(f"  - {name} (跳过：无 motion_ref_decoder)")


if __name__ == "__main__":
    main()
