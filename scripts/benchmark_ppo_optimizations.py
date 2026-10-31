"""Bounded PPO equivalence/fault-injection checks, without launching a simulator."""

import argparse
import copy
import datetime
import gc
import json
import os
from pathlib import Path
import tempfile
import time

import _bootstrap

_bootstrap.setup()

import torch
import yaml

from whole_body_tracking.rsl_rl.algorithms.ppo import PPO
from whole_body_tracking.rsl_rl.modules.sonic_robot_motion_actor_critic import SonicRobotMotionActorCritic

FLAGS = {
    "baseline": {},
    "input_grad": {"optimize_input_grad": True},
    "finite_checks": {"batch_finite_checks": True},
    "buffers": {"prune_unused_buffers": True},
    "combined": dict(optimize_input_grad=True, batch_finite_checks=True, prune_unused_buffers=True),
}


def cpu_copy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_copy(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(cpu_copy(v) for v in value)
    return value


def compare(a, b, path=""):
    """Assert exact equality, including optimizer moments and RNG state."""
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b), (path, float((a - b).abs().max()))
    elif isinstance(a, dict):
        assert a.keys() == b.keys(), path
        for k in a:
            compare(a[k], b[k], f"{path}/{k}")
    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            compare(x, y, f"{path}/{i}")
    else:
        assert a == b, (path, a, b)


def run_variant(args, flags, config, checkpoint):
    torch.manual_seed(1234)
    policy_cfg = dict(config["policy"])
    policy_cfg.pop("class_name", None)
    actor_obs = policy_cfg["proprio_dim"] * policy_cfg["history_length"] + policy_cfg["cmd_per_frame_dim"] * policy_cfg["cmd_window_len"]
    critic_obs = checkpoint["model_state_dict"]["critic.0.weight"].shape[1] if checkpoint else 17
    actions = checkpoint["model_state_dict"]["std"].numel() if checkpoint else 3
    policy = SonicRobotMotionActorCritic(actor_obs, critic_obs, actions, **policy_cfg).to(args.device)
    alg_cfg = {k: v for k, v in config["algorithm"].items() if k not in ("class_name", "amp_cfg")}
    alg_cfg.update(flags)
    alg = PPO(policy, device=args.device, **alg_cfg)
    alg.reset_value_loss_guard()
    if checkpoint:
        policy.load_state_dict(checkpoint["model_state_dict"])
        for group in ("actor", "critic"):
            optimizer = getattr(alg, f"{group}_optimizer")
            optimizer.load_state_dict(copy.deepcopy(checkpoint[f"{group}_optimizer_state_dict"]))
        alg.learning_rate = alg.actor_optimizer.param_groups[0]["lr"]
        alg.critic_learning_rate = alg.critic_optimizer.param_groups[0]["lr"]
    if args.gradient_penalty:
        alg.gradient_penalty_enabled = True
        alg.counter = 501
    command_dim = policy.cmd_window_flat_dim
    alg.init_storage("rl", args.num_envs, args.steps, [actor_obs], [critic_obs], [actions], [command_dim])
    if flags.get("prune_unused_buffers"):
        assert alg.storage.next_privileged_observations is None
        if not alg.motion_reconstruction_coef and not alg.cycle_consistency_coef:
            assert alg.storage.clean_command_observations is None
    storage_bytes = sum(t.numel() * t.element_size() for t in vars(alg.storage).values() if isinstance(t, torch.Tensor))
    with tempfile.TemporaryDirectory() as directory:
        alg.set_log_dir(directory)
        with torch.no_grad():
            for step in range(args.steps):
                obs = torch.randn(args.num_envs, actor_obs, device=args.device) * 0.2
                critic = torch.randn(args.num_envs, critic_obs, device=args.device) * 0.2
                clean = obs[:, -command_dim:].clone()
                alg.act(obs, critic, clean)
                rewards = torch.rand(args.num_envs, device=args.device) * 0.1
                dones = torch.zeros(args.num_envs, device=args.device, dtype=torch.long)
                dones[step::7] = 1
                alg.process_env_step(rewards, dones, {}, next_critic_obs=critic + 0.01)
            alg.compute_returns(critic)
        if args.device.startswith("cuda"):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        losses = alg.update()
        if args.device.startswith("cuda"):
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        result = cpu_copy(dict(
            model=policy.state_dict(),
            actor_optimizer=alg.actor_optimizer.state_dict(),
            critic_optimizer=alg.critic_optimizer.state_dict(),
            grads={k: p.grad for k, p in policy.named_parameters()},
            losses=losses, cpu_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state() if args.device.startswith("cuda") else None,
            guard=(alg.value_loss_ema, alg._value_loss_guard_count, alg._value_loss_guard_skips),
        ))
        stats = dict(update_s=elapsed, storage_mib=storage_bytes / 2**20,
                     peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20 if args.device.startswith("cuda") else None)
    del alg, policy
    gc.collect()
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()
    return result, stats


def parity(args):
    config = yaml.safe_load(Path(args.config).read_text()) if args.config else dict(
        policy=dict(proprio_dim=3, history_length=2, cmd_per_frame_dim=4, cmd_window_len=2,
                    token_dim=4, actor_hidden_dims=[16, 12], robot_encoder_hidden_dims=[12, 8],
                    critic_hidden_dims=[16, 8], motion_ref_decoder_hidden_dims=[12, 8],
                    enable_motion_reconstruction=args.auxiliary),
        algorithm=dict(num_learning_epochs=2, num_mini_batches=2, schedule="adaptive",
                       motion_reconstruction_coef=0.1 if args.auxiliary else 0.0,
                       cycle_consistency_coef=0.1 if args.auxiliary else 0.0),
    )
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False) if args.checkpoint else None
    reference = None
    report = {}
    for name, flags in FLAGS.items():
        state, stats = run_variant(args, flags, config, checkpoint)
        if reference is None:
            reference = state
        else:
            compare(reference, state)
        report[name] = dict(**stats, exact_equal=True)
        print(name, json.dumps(report[name]), flush=True)
    return report


def distributed_safety():
    """Inject NaN/Inf/loss failures on one rank; all ranks must reject then recover."""
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    torch.distributed.init_process_group("nccl", timeout=datetime.timedelta(seconds=60))
    device = f"cuda:{rank}"
    try:
        for enabled in (False, True):
            alg = PPO.__new__(PPO)
            alg.policy = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 1)).to(device)
            alg.rnd = None
            alg.device = device
            alg.batch_finite_checks = enabled
            alg.gpu_global_rank = rank
            alg.gpu_world_size = torch.distributed.get_world_size()
            alg._anomaly_logger = None
            for fault in ("none", "nan", "inf", "loss", "recovered"):
                for p in alg.policy.parameters():
                    p.grad = torch.ones_like(p) * (rank + 1)
                if rank == 3 and fault in ("nan", "inf"):
                    next(alg.policy.parameters()).grad.flatten()[0] = float(fault)
                ok = alg.reduce_parameters(local_bad=(rank == 3 and fault == "loss"))
                assert ok == (fault in ("none", "recovered")), (rank, enabled, fault)
                assert all(torch.isfinite(p.grad).all() for p in alg.policy.parameters())
                if ok:
                    expected = (alg.gpu_world_size + 1) / 2
                    assert all(torch.all(p.grad == expected) for p in alg.policy.parameters())
            torch.distributed.barrier()
        if rank == 0:
            print("DISTRIBUTED_SAFETY_PASS: 8 ranks, both modes, NaN/Inf/loss rejection and recovery", flush=True)
    finally:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--num_envs", type=int, default=16)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--config")
    parser.add_argument("--checkpoint")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--gradient_penalty", action="store_true")
    parser.add_argument("--auxiliary", action="store_true")
    parser.add_argument("--distributed_safety", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    # Match scripts/rsl_rl/train.py, including its existing TF32 policy.
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = False
    if args.device.startswith("cuda"):
        torch.cuda.set_device(args.device)
    if args.distributed_safety:
        distributed_safety()
    else:
        report = parity(args)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
