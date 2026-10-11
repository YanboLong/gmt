"""在单次 Isaac Sim 会话内批量转换目录下的动作文件到 npz，避免重复启动模拟。"""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path
from typing import Iterable

import _bootstrap

_bootstrap.setup()

import numpy as np
import torch

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="在单次 Isaac Sim 中批量转换目录下的动作文件为 npz")
parser.add_argument("--input_dir", type=Path, required=True, help="待转换文件所在目录")
parser.add_argument("--output_dir", type=Path, required=True, help="输出 npz 目录，自动创建")
parser.add_argument(
    "--exts",
    type=str,
    default=".npz,.pkl,.csv",
    help="需要处理的文件扩展名列表，逗号分隔（包含点），默认 .npz,.pkl,.csv",
)
parser.add_argument("--input_fps", type=int, default=30, help="输入 FPS（csv 时使用）")
parser.add_argument("--output_fps", type=int, default=50, help="输出 FPS")
parser.add_argument(
    "--frame_range",
    nargs=2,
    type=int,
    metavar=("START", "END"),
    help="帧范围：START END（含），仅对 csv 生效",
)
parser.add_argument(
    "--robot",
    type=_bootstrap.parse_robot,
    default="g1",
    help="机器人型号（g1, mirax2_1 / mirax2.1）",
)
parser.add_argument(
    "--overwrite",
    action="store_true",
    help="若目标文件已存在则覆盖；默认跳过已存在的输出文件",
)
_bootstrap.add_physics_arg(parser)
add_launcher_args(parser)
_bootstrap.add_legacy_headless_arg(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
args_cli.require_kit = True

from isaaclab.utils.math import axis_angle_from_quat, quat_apply, quat_conjugate, quat_mul, quat_slerp


def collect_inputs(input_dir: Path, exts: Iterable[str]) -> list[Path]:
    files: list[Path] = []
    for ext in exts:
        files.extend(sorted(input_dir.rglob(f"*{ext}")))
    return files


def output_path_for(input_dir: Path, output_dir: Path, motion_file: Path) -> Path:
    """输出路径保持相对 input_dir 的子目录层级，仅扩展名改为 .npz。"""
    rel_path = motion_file.resolve().relative_to(input_dir.resolve())
    return output_dir / rel_path.with_suffix(".npz")


def release_gpu_memory() -> None:
    """每个文件处理完后主动回收 Python / CUDA 缓存，避免批量任务内存持续上涨。"""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _ensure_numpy2_pickle_compat() -> None:
    """GMR 等工具用 NumPy 2.x 保存的 object 数组会 pickle ``numpy._core``，Isaac Lab 环境为 NumPy 1.x。"""
    import sys

    if "numpy._core" in sys.modules:
        return
    import numpy.core as _core

    sys.modules["numpy._core"] = _core
    # NumPy 1.x stubs do not declare these private extension modules.
    sys.modules["numpy._core.multiarray"] = getattr(_core, "multiarray")
    sys.modules["numpy._core.umath"] = getattr(_core, "umath")
    multiarray_umath = getattr(_core, "_multiarray_umath", None)
    if multiarray_umath is not None:
        sys.modules["numpy._core._multiarray_umath"] = multiarray_umath


def load_npz_compat(path: str | Path) -> dict[str, np.ndarray]:
    """加载 npz，兼容 NumPy 2.x 保存、NumPy 1.x 读取（object 数组 pickle 路径）。"""
    _ensure_numpy2_pickle_compat()
    with np.load(path, allow_pickle=True) as archive:
        return {key: archive[key] for key in archive.files}


class MotionLoader:
    def __init__(
        self,
        motion_file: str,
        input_fps: int,
        output_fps: int,
        device: torch.device,
        frame_range: tuple[int, int] | None,
    ):
        self.motion_file = motion_file
        self.input_fps = input_fps
        self.output_fps = output_fps
        self.input_dt = 1.0 / self.input_fps
        self.output_dt = 1.0 / self.output_fps
        self.current_idx = 0
        self.device = device
        self.frame_range = frame_range
        if motion_file.endswith(".csv"):
            self._load_motion_csv()
        else:
            # 兼容 .npz / .pkl
            self._load_motion_npz()
        self._interpolate_motion()
        self._compute_velocities()

    def release(self) -> None:
        """释放插值后的 GPU 张量，便于批量处理时复用显存。"""
        for name in (
            "motion_base_poss_input",
            "motion_base_rots_input",
            "motion_dof_poss_input",
            "motion_base_poss",
            "motion_base_rots",
            "motion_dof_poss",
            "motion_base_lin_vels",
            "motion_dof_vels",
            "motion_base_ang_vels",
        ):
            tensor = getattr(self, name, None)
            if isinstance(tensor, torch.Tensor):
                delattr(self, name)

    def _load_motion_csv(self):
        if self.frame_range is None:
            motion = torch.from_numpy(np.loadtxt(self.motion_file, delimiter=","))
        else:
            motion = torch.from_numpy(
                np.loadtxt(
                    self.motion_file,
                    delimiter=",",
                    skiprows=self.frame_range[0] - 1,
                    max_rows=self.frame_range[1] - self.frame_range[0] + 1,
                )
            )
        from whole_body_tracking.utils.helpers import as_xyzw_quats

        motion = motion.to(torch.float32).to(self.device)
        self.motion_base_poss_input = motion[:, :3] - motion[0, :3]
        self.motion_base_rots_input, _ = as_xyzw_quats(motion[:, 3:7])
        self.motion_dof_poss_input = motion[:, 7:]
        self.joint_names = None  # csv 输入无关节名
        self.input_frames = motion.shape[0]
        self.duration = (self.input_frames - 1) * self.input_dt
        print(f"[INFO] Motion loaded ({self.motion_file}), duration: {self.duration:.2f}s, frames: {self.input_frames}")

    def _align_rotations(self, rotations: np.ndarray, poss: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Align clip so frame-0 is at origin with yaw stripped. Quats are xyzw."""
        rotations = torch.from_numpy(rotations).to(torch.float32).to(self.device)
        poss = torch.from_numpy(poss).to(torch.float32).to(self.device)
        first_rot = rotations[0]
        first_pos = poss[0].clone()

        z_axis = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32, device=self.device)
        z_rot = quat_apply(first_rot, z_axis)
        if z_rot[2] < 0:
            flip_quat = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=self.device)
            first_rot = quat_mul(flip_quat, first_rot)
            rotations = quat_mul(flip_quat[None, :], rotations)
            poss = quat_apply(flip_quat[None, :].expand(poss.shape[0], -1), poss)
            first_pos = poss[0].clone()

        x, y, z, w = first_rot.unbind(-1)
        yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        half_yaw = yaw * 0.5
        zeros = torch.zeros((), dtype=torch.float32, device=self.device)
        first_yaw_quat = torch.stack([zeros, zeros, torch.sin(half_yaw), torch.cos(half_yaw)], dim=-1)
        first_yaw_conj = quat_conjugate(first_yaw_quat)

        poss = poss - first_pos
        poss[..., 2] = poss[..., 2] + first_pos[2] + 0.02
        first_yaw_conj_expanded = first_yaw_conj[None, :].expand(poss.shape[0], -1)
        poss = quat_apply(first_yaw_conj_expanded, poss)
        rotations = quat_mul(first_yaw_conj_expanded, rotations)

        return rotations.cpu().numpy(), poss.cpu().numpy()

    def _load_motion_npz(self):
        skip_frames = 10
        curr_motion = load_npz_compat(self.motion_file)
        poss = curr_motion["root_pos"][skip_frames:-skip_frames].copy()
        # Source retarget dumps store root_rot as xyzw.
        rots = curr_motion["root_rot"][skip_frames:-skip_frames].copy()
        dof_pos = curr_motion["dof_pos"][skip_frames:-skip_frames].copy()
        joint_names = curr_motion.get("joint_list", None)
        from whole_body_tracking.utils.helpers import npz_scalar

        input_fps = int(npz_scalar(curr_motion["fps"]))

        rots, poss = self._align_rotations(rots, poss)

        print(f"[INFO] root_pos[0]: {poss[0]}")
        self.motion_base_poss_input = torch.from_numpy(poss).to(torch.float32).to(self.device)
        self.motion_base_rots_input = torch.from_numpy(rots).to(torch.float32).to(self.device)
        self.motion_dof_poss_input = torch.from_numpy(dof_pos).to(torch.float32).to(self.device)
        del poss, rots, dof_pos

        self.joint_names = joint_names
        self.input_frames = self.motion_base_poss_input.shape[0]
        self.input_fps = input_fps
        self.input_dt = 1.0 / self.input_fps
        self.duration = (self.input_frames - 1) * self.input_dt
        print(
            f"[INFO] Motion loaded ({self.motion_file}), duration: {self.duration:.2f}s, "
            f"frames: {self.input_frames} fps: {self.input_fps}"
        )

    def _interpolate_motion(self):
        times = torch.arange(0, self.duration, self.output_dt, device=self.device, dtype=torch.float32)
        self.output_frames = times.shape[0]
        index_0, index_1, blend = self._compute_frame_blend(times)
        self.motion_base_poss = self._lerp(
            self.motion_base_poss_input[index_0],
            self.motion_base_poss_input[index_1],
            blend.unsqueeze(1),
        )
        self.motion_base_rots = self._slerp(
            self.motion_base_rots_input[index_0],
            self.motion_base_rots_input[index_1],
            blend,
        )
        self.motion_dof_poss = self._lerp(
            self.motion_dof_poss_input[index_0],
            self.motion_dof_poss_input[index_1],
            blend.unsqueeze(1),
        )
        print(
            f"[INFO] Motion interpolated, input frames: {self.input_frames}, input fps: {self.input_fps}, "
            f"output frames: {self.output_frames}, output fps: {self.output_fps}"
        )

    def _lerp(self, a: torch.Tensor, b: torch.Tensor, blend: torch.Tensor) -> torch.Tensor:
        return a * (1 - blend) + b * blend

    def _slerp(self, a: torch.Tensor, b: torch.Tensor, blend: torch.Tensor) -> torch.Tensor:
        slerped_quats = torch.zeros_like(a)
        for i in range(a.shape[0]):
            slerped_quats[i] = quat_slerp(a[i], b[i], blend[i])  # type: ignore
        return slerped_quats

    def _compute_frame_blend(self, times: torch.Tensor):
        phase = times / self.duration
        index_0 = (phase * (self.input_frames - 1)).floor().long()
        index_1 = torch.minimum(index_0 + 1, torch.tensor(self.input_frames - 1, device=times.device))
        blend = phase * (self.input_frames - 1) - index_0
        return index_0, index_1, blend

    def _compute_velocities(self):
        self.motion_base_lin_vels = torch.gradient(self.motion_base_poss, spacing=self.output_dt, dim=0)[0]
        self.motion_dof_vels = torch.gradient(self.motion_dof_poss, spacing=self.output_dt, dim=0)[0]
        self.motion_base_ang_vels = self._so3_derivative(self.motion_base_rots, self.output_dt)

    def _so3_derivative(self, rotations: torch.Tensor, dt: float) -> torch.Tensor:
        q_prev, q_next = rotations[:-2], rotations[2:]
        q_rel = quat_mul(q_next, quat_conjugate(q_prev))  # shape (B−2, 4)
        omega = axis_angle_from_quat(q_rel) / (2.0 * dt)  # shape (B−2, 3)
        omega = torch.cat([omega[:1], omega, omega[-1:]], dim=0)  # repeat first and last sample
        return omega

    def get_next_state(self):
        state = (
            self.motion_base_poss[self.current_idx : self.current_idx + 1],
            self.motion_base_rots[self.current_idx : self.current_idx + 1],
            self.motion_base_lin_vels[self.current_idx : self.current_idx + 1],
            self.motion_base_ang_vels[self.current_idx : self.current_idx + 1],
            self.motion_dof_poss[self.current_idx : self.current_idx + 1],
            self.motion_dof_vels[self.current_idx : self.current_idx + 1],
        )
        self.current_idx += 1
        reset_flag = False
        if self.current_idx >= self.output_frames:
            self.current_idx = 0
            reset_flag = True
        return state, reset_flag


def run_simulator(
    sim,
    scene,
    motion: MotionLoader,
    output_file: Path,
    *,
    headless: bool,
):
    robot = scene["robot"]
    robot_joint_indexes = (
        robot.find_joints(motion.joint_names, preserve_order=True)[0] if motion.joint_names is not None else slice(None)
    )

    num_frames = motion.output_frames
    root_states = robot.data.default_root_state.torch.clone()
    joint_pos = robot.data.default_joint_pos.torch.clone()
    joint_vel = robot.data.default_joint_vel.torch.clone()
    log = {
        "fps": motion.output_fps,
        "joint_pos": np.empty((num_frames, robot.data.joint_pos.torch.shape[1]), dtype=np.float32),
        "joint_vel": np.empty((num_frames, robot.data.joint_vel.torch.shape[1]), dtype=np.float32),
        "body_pos_w": np.empty((num_frames, robot.data.body_pos_w.torch.shape[1], 3), dtype=np.float32),
        "body_quat_w": np.empty((num_frames, robot.data.body_quat_w.torch.shape[1], 4), dtype=np.float32),
        "body_lin_vel_w": np.empty((num_frames, robot.data.body_lin_vel_w.torch.shape[1], 3), dtype=np.float32),
        "body_ang_vel_w": np.empty((num_frames, robot.data.body_ang_vel_w.torch.shape[1], 3), dtype=np.float32),
    }
    physics_dt = sim.get_physics_dt()

    for frame_idx in range(num_frames):
        root_states[:, :3] = motion.motion_base_poss[frame_idx : frame_idx + 1]
        root_states[:, :2] += scene.env_origins[:, :2]
        root_states[:, 3:7] = motion.motion_base_rots[frame_idx : frame_idx + 1]
        root_states[:, 7:10] = motion.motion_base_lin_vels[frame_idx : frame_idx + 1]
        root_states[:, 10:] = motion.motion_base_ang_vels[frame_idx : frame_idx + 1]
        robot.write_root_state_to_sim(root_states)

        joint_pos[:, robot_joint_indexes] = motion.motion_dof_poss[frame_idx : frame_idx + 1]
        joint_vel[:, robot_joint_indexes] = motion.motion_dof_vels[frame_idx : frame_idx + 1]
        robot.write_joint_state_to_sim(joint_pos, joint_vel)

        # headless 批量转换无需渲染管线，可显著降低 Omniverse 内存累积
        if not headless:
            sim.render()
            pos_lookat = root_states[0, :3].cpu().numpy()
            sim.set_camera_view(pos_lookat + np.array([2.0, 2.0, 0.5]), pos_lookat)
        scene.update(physics_dt)

        log["joint_pos"][frame_idx] = robot.data.joint_pos.torch[0].detach().cpu().numpy()
        log["joint_vel"][frame_idx] = robot.data.joint_vel.torch[0].detach().cpu().numpy()
        log["body_pos_w"][frame_idx] = robot.data.body_pos_w.torch[0].detach().cpu().numpy()
        log["body_quat_w"][frame_idx] = robot.data.body_quat_w.torch[0].detach().cpu().numpy()
        log["body_lin_vel_w"][frame_idx] = robot.data.body_lin_vel_w.torch[0].detach().cpu().numpy()
        log["body_ang_vel_w"][frame_idx] = robot.data.body_ang_vel_w.torch[0].detach().cpu().numpy()

    for k, v in log.items():
        if k == "fps":
            continue
        print(f"{k}: {v.shape}")
    log["quat_order"] = "xyzw"
    output_file.parent.mkdir(parents=True, exist_ok=True)
    print(f"[INFO]: Saving motion to {output_file}")
    np.savez(output_file, **log)


def main():
    

    input_dir = args_cli.input_dir.resolve()
    output_dir = args_cli.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    exts = [ext.strip() for ext in args_cli.exts.split(",") if ext.strip()]
    inputs = collect_inputs(input_dir, exts)
    if not inputs:
        print(f"[WARN] 在 {input_dir} 中未找到扩展名 {exts} 的文件")
        return

    with launch_simulation(_bootstrap.make_cli_physics_cfg(args_cli), args_cli) as physics_cfg:
        import isaaclab.sim as sim_utils
        from isaaclab.scene import InteractiveScene
        from isaaclab.sim import SimulationContext

        sim_cfg = _bootstrap.make_kit_sim_cfg(
            dt=1.0 / args_cli.output_fps, device=args_cli.device, physics_cfg=physics_cfg
        )
        sim = SimulationContext(sim_cfg)
        scene = InteractiveScene(_bootstrap.make_replay_scene_cfg(args_cli.robot))
        sim.reset()

        if not args_cli.headless:
            print("[WARN] 批量转换建议加 --headless，否则每帧渲染会导致内存持续上涨")

        success, skipped, failed = 0, 0, 0
        for motion_file in inputs:
            out_file = output_path_for(input_dir, output_dir, motion_file)
            if out_file.exists() and not args_cli.overwrite:
                print(f"[SKIP] {motion_file} -> {out_file} 已存在，使用 --overwrite 覆盖")
                skipped += 1
                continue

            print(f"[RUN] {motion_file} -> {out_file}")
            motion = None
            try:
                motion = MotionLoader(
                    motion_file=str(motion_file),
                    input_fps=args_cli.input_fps,
                    output_fps=args_cli.output_fps,
                    device=sim.device,
                    frame_range=tuple(args_cli.frame_range) if args_cli.frame_range else None,
                )
                run_simulator(sim, scene, motion, out_file, headless=args_cli.headless)
                success += 1
                print(f"[OK] {motion_file} -> {out_file}")
            except Exception as exc:  # noqa: BLE001
                failed += 1
                print(f"[FAIL] {motion_file}，异常：{exc}")
            finally:
                if motion is not None:
                    motion.release()
                release_gpu_memory()

        print(f"[DONE] 成功 {success} 个，跳过 {skipped} 个，失败 {failed} 个；输出目录：{output_dir}")


if __name__ == "__main__":
    main()

