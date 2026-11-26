import os
from pathlib import Path

from whole_body_tracking.rsl_rl.env import VecEnv
from whole_body_tracking.rsl_rl.runners.on_policy_runner import OnPolicyRunner
from whole_body_tracking.utils.checkpoint_paths import run_directory
from whole_body_tracking.utils.rknn_export import export_checkpoint_rknn


class MyOnPolicyRunner(OnPolicyRunner):
    def save(self, path: str, infos=None):
        """Save the model and training information."""
        super().save(path, infos)
        if not getattr(self, "_checkpoint_staging", False):
            self._after_checkpoint(path)

    def _after_checkpoint(self, path):
        from whole_body_tracking.utils.exporter import attach_onnx_metadata, export_motion_policy_as_onnx

        export_model_dir = str(run_directory(path) / "exported")
        try:
            exported = export_motion_policy_as_onnx(
                self.env.unwrapped, self.alg.policy, normalizer=self.obs_normalizer, path=export_model_dir
            )
            attach_onnx_metadata(self.env.unwrapped, "none", export_model_dir)
        except Exception as exc:
            print(f"[WARN] ONNX export failed (checkpoint still saved): {exc}")
        else:
            export_checkpoint_rknn({Path(model).with_suffix(".rknn").name: Path(model) for model in exported}, path)
        # if self.logger_type in ["wandb"]:
        #     policy_path = path.split("model")[0]
        #     filename = policy_path.split("/")[-2] + ".onnx"
        #     export_policy_as_onnx(self.alg.policy, normalizer=self.obs_normalizer, path=policy_path, filename=filename)
        #     attach_onnx_metadata(self.env.unwrapped, wandb.run.name, path=policy_path, filename=filename)
        #     wandb.save(policy_path + filename, base_path=os.path.dirname(policy_path))


class MotionOnPolicyRunner(OnPolicyRunner):
    def __init__(
        self, env: VecEnv, train_cfg: dict, log_dir: str | None = None, device="cpu", registry_name: str = None
    ):
        super().__init__(env, train_cfg, log_dir, device)
        self.registry_name = registry_name

    def save(self, path: str, infos=None):
        """Save the model and training information."""
        super().save(path, infos)
        if not getattr(self, "_checkpoint_staging", False):
            self._after_checkpoint(path)

    def _after_checkpoint(self, path):
        from whole_body_tracking.utils.exporter import attach_onnx_metadata, export_motion_policy_as_onnx

        export_model_dir = str(run_directory(path) / "exported")
        try:
            exported = export_motion_policy_as_onnx(
                self.env.unwrapped, self.alg.policy, normalizer=self.obs_normalizer, path=export_model_dir
            )
            attach_onnx_metadata(self.env.unwrapped, "none", export_model_dir)
        except Exception as exc:
            print(f"[WARN] ONNX export failed (checkpoint still saved): {exc}")
        else:
            export_checkpoint_rknn({Path(model).with_suffix(".rknn").name: Path(model) for model in exported}, path)
        # if self.logger_type in ["wandb"]:
        #     policy_path = path.split("model")[0]
        #     filename = policy_path.split("/")[-2] + ".onnx"
        #     export_motion_policy_as_onnx(
        #         self.env.unwrapped, self.alg.policy, normalizer=self.obs_normalizer, path=policy_path, filename=filename
        #     )
        #     attach_onnx_metadata(self.env.unwrapped, wandb.run.name, path=policy_path, filename=filename)
        #     wandb.save(policy_path + filename, base_path=os.path.dirname(policy_path))

        #     # link the artifact registry to this run
        #     if self.registry_name is not None:
        #         wandb.run.use_artifact(self.registry_name)
        #         self.registry_name = None
