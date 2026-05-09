"""This script replay a motion from a csv file and output it to a npz file

.. code-block:: bash

    # Usage
    python csv_to_npz.py --input_file LAFAN/dance1_subject2.csv --input_fps 30 --frame_range 122 722 \
    --output_file ./motions/dance1_subject2.npz --output_fps 50
"""

"""Launch Isaac Sim Simulator first."""

import argparse
import numpy as np
import xml.etree.ElementTree as ET

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="Replay motion from csv file and output to npz file.")
parser.add_argument("--input_file", type=str, required=True, help="The path to the input motion csv file.")
parser.add_argument("--input_fps", type=int, default=30, help="The fps of the input motion.")
parser.add_argument(
    "--frame_range",
    nargs=2,
    type=int,
    metavar=("START", "END"),
    help=(
        "frame range: START END (both inclusive). The frame index starts from 1. If not provided, all frames will be"
        " loaded."
    ),
)
# parser.add_argument("--output_name", type=str, required=True, help="The name of the motion npz file.")
parser.add_argument("--output_fps", type=int, default=50, help="The fps of the output motion.")
parser.add_argument("--output_file", type=str, required=True, help="The path to the output motion npz file.")
parser.add_argument("--robot", type=str, default="g1", help="The robot to use.")

# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli = parser.parse_args()

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.utils.math import axis_angle_from_quat, quat_conjugate, quat_mul, quat_slerp

##
# Pre-defined configs
##
from whole_body_tracking.robots.g1 import G1_CYLINDER_CFG
from whole_body_tracking.robots.mirax3 import MIRAX3_CYLINDER_CFG
from whole_body_tracking.robots.mirox1 import MIROX1_CYLINDER_CFG
from whole_body_tracking.robots.mirax2 import MIRAX2_CYLINDER_CFG
from whole_body_tracking.robots.mirax2_1 import MIRAX2_1_CYLINDER_CFG

@configclass
class ReplayMotionsSceneCfg(InteractiveSceneCfg):
    """Configuration for a replay motions scene."""

    # ground plane
    ground = AssetBaseCfg(prim_path="/World/defaultGroundPlane", spawn=sim_utils.GroundPlaneCfg())

    # lights
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )
    if args_cli.robot == "mirax2":
        # articulation
        robot: ArticulationCfg = MIRAX2_CYLINDER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    elif args_cli.robot == "mirax2_1":
        # articulation
        robot: ArticulationCfg = MIRAX2_1_CYLINDER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    elif args_cli.robot == "mirax3":
        # articulation
        robot: ArticulationCfg = MIRAX3_CYLINDER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    elif args_cli.robot == "mirox1":
        # articulation
        robot: ArticulationCfg = MIROX1_CYLINDER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    elif args_cli.robot == "g1":
    # articulation
        robot: ArticulationCfg = G1_CYLINDER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")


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
        self.joint_names: list[str] | None = None
        if motion_file.endswith(".csv"):
            self._load_motion()
        elif motion_file.endswith(".npz"):
            self._load_motion_pkl()
        self._interpolate_motion()
        self._compute_velocities()

    def _load_motion(self):
        """Loads the motion from the csv file."""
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
        motion = motion.to(torch.float32).to(self.device)
        self.motion_base_poss_input = motion[:, :3] - motion[0, :3]
        self.motion_base_rots_input = motion[:, 3:7]
        self.motion_base_rots_input = self.motion_base_rots_input[:, [3, 0, 1, 2]]  # convert to wxyz
        self.motion_dof_poss_input = motion[:, 7:]

        self.input_frames = motion.shape[0]
        self.duration = (self.input_frames - 1) * self.input_dt
        print(f"Motion loaded ({self.motion_file}), duration: {self.duration} sec, frames: {self.input_frames}")
    
    # def _align_rotations(self, rotations: np.ndarray) -> np.ndarray:
    #     # 将第一帧旋转到世界坐标系
    #     # 先将numpy转为torch tensor
    #     rotations = torch.from_numpy(rotations).to(torch.float32).to(self.device)
    #     # 将第一帧旋转到世界坐标系
    #     first_rot = rotations[0]
        
    #     first_rot_conj = quat_conjugate(first_rot)
    #     # first_rot_conj的形状为4， 复制为(rotations.shape[0], 4)
    #     first_rot_conj = first_rot_conj[None, :].expand(rotations.shape[0], -1)

    #     rotations = quat_mul(first_rot_conj, rotations)
    #     # 将torch tensor转为numpy
    #     rotations = rotations.cpu().numpy()
    #     return rotations
    
    def _align_rotations(self, rotations: np.ndarray, poss: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # 将numpy转为torch tensor
        rotations = torch.from_numpy(rotations).to(torch.float32).to(self.device)  # type: ignore
        poss = torch.from_numpy(poss).to(torch.float32).to(self.device)  # type: ignore
        first_rot = rotations[0]
        first_pos = poss[0].clone()

        # 检查第一帧z轴朝向
        z_axis = torch.tensor([0, 0, 1], dtype=torch.float32, device=self.device)
        
        # 用四元数旋转向量 (支持批量)
        def quat_apply(q, v):
            # q: (..., 4), v: (..., 3)
            qvec = q[..., 1:]
            uv = torch.cross(qvec, v, dim=-1)
            uuv = torch.cross(qvec, uv, dim=-1)
            return v + 2 * (q[..., 0:1] * uv + uuv)
        
        # 从四元数提取yaw角 (q: [w, x, y, z])
        def quat_to_yaw(q):
            w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
            yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            return yaw
        
        # 从yaw角创建四元数 (仅绕z轴旋转)
        def yaw_to_quat(yaw):
            half_yaw = yaw / 2
            w = torch.cos(half_yaw)
            z = torch.sin(half_yaw)
            zeros = torch.zeros_like(w)
            return torch.stack([w, zeros, zeros, z], dim=-1)
        
        z_rot = quat_apply(first_rot, z_axis)
        if z_rot[2] < 0:  # z分量为负，头朝下
            # 生成绕x轴180度的四元数 [w, x, y, z]
            flip_quat = torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=torch.float32, device=self.device)
            first_rot = quat_mul(flip_quat, first_rot)
            # 对所有帧补偿
            rotations = quat_mul(flip_quat[None, :], rotations)
            # 对位置也应用翻转 (绕原点旋转)
            poss = quat_apply(flip_quat[None, :].expand(poss.shape[0], -1), poss)
            first_pos = poss[0].clone()

        # 只提取第一帧的yaw角，创建仅yaw的四元数
        first_yaw = quat_to_yaw(first_rot)
        first_yaw_quat = yaw_to_quat(first_yaw)
        first_yaw_conj = quat_conjugate(first_yaw_quat)

        # 将位置平移到第一帧为原点，只平移xy，保留z
        poss = poss - first_pos
        poss[..., 2] = poss[..., 2] + first_pos[2]
        
        # 对位置只应用yaw旋转的逆 (绕z轴旋转)
        first_yaw_conj_expanded = first_yaw_conj[None, :].expand(poss.shape[0], -1)
        poss = quat_apply(first_yaw_conj_expanded, poss)

        # 对旋转只应用yaw旋转的逆，保留roll和pitch
        first_yaw_conj_expanded = first_yaw_conj[None, :].expand(rotations.shape[0], -1)
        rotations = quat_mul(first_yaw_conj_expanded, rotations)
        
        rotations = rotations.cpu().numpy()  # type: ignore
        poss = poss.cpu().numpy()  # type: ignore
        return rotations, poss
        
    def _load_motion_pkl(self):
        """Loads the motion from the pkl file."""
        skip_frames = 10
        curr_motion = np.load(self.motion_file, allow_pickle=True)

        poss = curr_motion["root_pos"][skip_frames:-skip_frames].copy()
        rots = curr_motion["root_rot"][skip_frames:-skip_frames, [3, 0, 1, 2]].copy()
        dof_pos = curr_motion["dof_pos"][skip_frames:-skip_frames].copy()
        rots, poss = self._align_rotations(rots, poss)
        
        print(f"FFFF root_pos: {poss[0]}")
        self.motion_base_poss_input = torch.from_numpy(poss).to(torch.float32).to(self.device)
        # self.motion_base_poss_input[:150, 2] += 0.12
        self.motion_base_rots_input = torch.from_numpy(rots).to(torch.float32).to(self.device)
        self.motion_dof_poss_input = torch.from_numpy(dof_pos).to(torch.float32).to(self.device)

        if "joint_list" in curr_motion.files:
            self.joint_names = curr_motion["joint_list"].tolist()
        else:
            self.joint_names = None
            print("[WARN]: joint_list not found in motion file; using imported robot joint order.")
        self.input_frames = self.motion_base_poss_input.shape[0]
        self.input_fps = curr_motion["fps"]
        self.input_dt = 1.0 / self.input_fps
        self.duration = (self.input_frames - 1) * self.input_dt
        print(f"Motion loaded ({self.motion_file}), duration: {self.duration} sec, frames: {self.input_frames} fps: {self.input_fps}")

    def _interpolate_motion(self):
        """Interpolates the motion to the output fps."""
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
            f"Motion interpolated, input frames: {self.input_frames}, input fps: {self.input_fps}, output frames:"
            f" {self.output_frames}, output fps: {self.output_fps}"
        )

    def _lerp(self, a: torch.Tensor, b: torch.Tensor, blend: torch.Tensor) -> torch.Tensor:
        """Linear interpolation between two tensors."""
        return a * (1 - blend) + b * blend

    def _slerp(self, a: torch.Tensor, b: torch.Tensor, blend: torch.Tensor) -> torch.Tensor:
        """Spherical linear interpolation between two quaternions."""
        slerped_quats = torch.zeros_like(a)
        for i in range(a.shape[0]):
            slerped_quats[i] = quat_slerp(a[i], b[i], blend[i])  # type: ignore
        return slerped_quats

    def _compute_frame_blend(self, times: torch.Tensor) -> torch.Tensor:
        """Computes the frame blend for the motion."""
        phase = times / self.duration
        index_0 = (phase * (self.input_frames - 1)).floor().long()
        index_1 = torch.minimum(index_0 + 1, torch.tensor(self.input_frames - 1))
        blend = phase * (self.input_frames - 1) - index_0
        return index_0, index_1, blend

    def _compute_velocities(self):
        """Computes the velocities of the motion."""
        self.motion_base_lin_vels = torch.gradient(self.motion_base_poss, spacing=self.output_dt, dim=0)[0]
        self.motion_dof_vels = torch.gradient(self.motion_dof_poss, spacing=self.output_dt, dim=0)[0]
        self.motion_base_ang_vels = self._so3_derivative(self.motion_base_rots, self.output_dt)

    def _so3_derivative(self, rotations: torch.Tensor, dt: float) -> torch.Tensor:
        """Computes the derivative of a sequence of SO3 rotations.

        Args:
            rotations: shape (B, 4).
            dt: time step.
        Returns:
            shape (B, 3).
        """
        q_prev, q_next = rotations[:-2], rotations[2:]
        q_rel = quat_mul(q_next, quat_conjugate(q_prev))  # shape (B−2, 4)

        omega = axis_angle_from_quat(q_rel) / (2.0 * dt)  # shape (B−2, 3)
        omega = torch.cat([omega[:1], omega, omega[-1:]], dim=0)  # repeat first and last sample
        return omega

    def get_next_state(
        self,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Gets the next state of the motion."""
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


def _get_urdf_joint_names(robot) -> list[str]:
    """Return movable joint names in the source URDF order."""
    asset_path = getattr(getattr(robot.cfg, "spawn", None), "asset_path", None)
    if asset_path is None:
        raise ValueError("Cannot infer URDF path from robot.cfg.spawn.asset_path.")

    root = ET.parse(asset_path).getroot()
    joint_names = [
        joint.attrib["name"]
        for joint in root.findall("joint")
        if joint.attrib.get("type", "fixed") != "fixed" and "name" in joint.attrib
    ]
    if not joint_names:
        raise ValueError(f"No movable joints found in URDF: {asset_path}")
    return joint_names


def run_simulator(sim: sim_utils.SimulationContext, scene: InteractiveScene):
    """Runs the simulation loop."""
    # Load motion
    motion = MotionLoader(
        motion_file=args_cli.input_file,
        input_fps=args_cli.input_fps,
        output_fps=args_cli.output_fps,
        device=sim.device,
        frame_range=args_cli.frame_range,
    )

    # Extract scene entities
    robot = scene["robot"]
    if motion.joint_names is None:
        urdf_joint_names = _get_urdf_joint_names(robot)
        num_motion_joints = motion.motion_dof_poss.shape[1]
        if num_motion_joints != len(urdf_joint_names):
            raise ValueError(
                "Motion file does not contain joint_list, so joint positions are assumed to follow the source URDF "
                f"movable joint order. Dimension mismatch: motion has {num_motion_joints} joints, "
                f"URDF has {len(urdf_joint_names)} movable joints."
            )
        robot_joint_indexes = robot.find_joints(urdf_joint_names, preserve_order=True)[0]
        print("[INFO]: joint_list not found; using source URDF movable joint order.")
    else:
        robot_joint_indexes = robot.find_joints(motion.joint_names, preserve_order=True)[0]

    # ------- data logger -------------------------------------------------------
    log = {
        "fps": [args_cli.output_fps],
        "joint_pos": [],
        "joint_vel": [],
        "body_pos_w": [],
        "body_quat_w": [],
        "body_lin_vel_w": [],
        "body_ang_vel_w": [],
    }
    file_saved = False
    # --------------------------------------------------------------------------

    # Simulation loop
    while simulation_app.is_running():
        (
            (
                motion_base_pos,
                motion_base_rot,
                motion_base_lin_vel,
                motion_base_ang_vel,
                motion_dof_pos,
                motion_dof_vel,
            ),
            reset_flag,
        ) = motion.get_next_state()

        # set root state
        root_states = robot.data.default_root_state.clone()
        root_states[:, :3] = motion_base_pos
        root_states[:, :2] += scene.env_origins[:, :2]
        root_states[:, 3:7] = motion_base_rot
        root_states[:, 7:10] = motion_base_lin_vel
        root_states[:, 10:] = motion_base_ang_vel
        robot.write_root_state_to_sim(root_states)

        # set joint state
        joint_pos = robot.data.default_joint_pos.clone()
        joint_vel = robot.data.default_joint_vel.clone()
        joint_pos[:, robot_joint_indexes] = motion_dof_pos
        joint_vel[:, robot_joint_indexes] = motion_dof_vel
        robot.write_joint_state_to_sim(joint_pos, joint_vel)
        sim.render()  # We don't want physic (sim.step())
        scene.update(sim.get_physics_dt())

        pos_lookat = root_states[0, :3].cpu().numpy()
        sim.set_camera_view(pos_lookat + np.array([2.0, 2.0, 0.5]), pos_lookat)

        if not file_saved:
            log["joint_pos"].append(robot.data.joint_pos[0, :].cpu().numpy().copy())
            log["joint_vel"].append(robot.data.joint_vel[0, :].cpu().numpy().copy())
            log["body_pos_w"].append(robot.data.body_pos_w[0, :].cpu().numpy().copy())
            log["body_quat_w"].append(robot.data.body_quat_w[0, :].cpu().numpy().copy())
            log["body_lin_vel_w"].append(robot.data.body_lin_vel_w[0, :].cpu().numpy().copy())
            log["body_ang_vel_w"].append(robot.data.body_ang_vel_w[0, :].cpu().numpy().copy())

        if reset_flag and not file_saved:
            file_saved = True
            for k in (
                "joint_pos",
                "joint_vel",
                "body_pos_w",
                "body_quat_w",
                "body_lin_vel_w",
                "body_ang_vel_w",
            ):
                log[k] = np.stack(log[k], axis=0)
            # 打印log中的各个字段的形状
            for k, v in log.items():
                if k in ["fps"]:
                    continue
                print(f"{k}: {v.shape}")
            out_file = args_cli.output_file
            print(f"[INFO]: Saving motion to {out_file}")
            np.savez(out_file, **log)
            return
            # np.savez("/tmp/motion.npz", **log)

            # import wandb

            # COLLECTION = args_cli.output_name
            # run = wandb.init(project="csv_to_npz", name=COLLECTION)
            # print(f"[INFO]: Logging motion to wandb: {COLLECTION}")
            # REGISTRY = "motions"
            # logged_artifact = run.log_artifact(artifact_or_path="/tmp/motion.npz", name=COLLECTION, type=REGISTRY)
            # run.link_artifact(artifact=logged_artifact, target_path=f"wandb-registry-{REGISTRY}/{COLLECTION}")
            # print(f"[INFO]: Motion saved to wandb registry: {REGISTRY}/{COLLECTION}")


def main():
    """Main function."""
    # Load kit helper
    sim_cfg = sim_utils.SimulationCfg(device=args_cli.device)
    sim_cfg.dt = 1.0 / args_cli.output_fps
    sim = SimulationContext(sim_cfg)
    # Design scene
    scene_cfg = ReplayMotionsSceneCfg(num_envs=1, env_spacing=2.0)
    scene = InteractiveScene(scene_cfg)
    # Play the simulator
    sim.reset()
    # Now we are ready!
    print("[INFO]: Setup complete...")
    # Run the simulator
    run_simulator(
        sim,
        scene
    )


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
