"""Task-owned reward, error and termination parameters.

The schema deliberately imports neither IsaacLab nor the task registry: old
checkpoints can be restored/exported without starting a simulator. Environments
own an independent instance at ``env.mdp``. Defaults reproduce historical runs.
"""

from copy import deepcopy
from dataclasses import asdict, dataclass, field, fields, is_dataclass
import math


@dataclass
class GaussianRewardCfg:
    weight: float = 1.0
    std: float = 1.0


@dataclass
class TrackingRewardsCfg:
    motion_body_pos: GaussianRewardCfg = field(default_factory=lambda: GaussianRewardCfg(1.0, 0.3))
    motion_body_ori: GaussianRewardCfg = field(default_factory=lambda: GaussianRewardCfg(1.0, 0.4))
    motion_body_lin_vel: GaussianRewardCfg = field(default_factory=lambda: GaussianRewardCfg(1.0, 1.0))
    motion_body_ang_vel: GaussianRewardCfg = field(default_factory=lambda: GaussianRewardCfg(1.0, 3.14))
    motion_global_root_pos: GaussianRewardCfg = field(default_factory=lambda: GaussianRewardCfg(0.5, 0.3))
    motion_global_root_ori: GaussianRewardCfg = field(default_factory=lambda: GaussianRewardCfg(0.5, 0.4))
    action_rate_l2: float = -0.1
    joint_limit: float = -2.0


@dataclass
class SonicRewardsCfg:
    # Historical fallback for checkpoints without explicit MDP metadata.
    # The current Flat-GMT task selects revision 2 and weight 2 in its env cfg.
    tracking_vr_5point_local: GaussianRewardCfg = field(default_factory=lambda: GaussianRewardCfg(3.0, 0.1))
    vr_revision: int = 1
    anti_shake_ang_vel: float = -0.005
    anti_shake_threshold: float = 1.5
    motor_tn_serial: float = -1.0
    motor_tn_parallel: float = -1.0
    lambda_soft: float = 0.05
    lambda_violation: float = 5.0
    soft_exponent: float = 8
    violation_exponent: float = 2
    utilization_cap: float = 2.0

    def weights(self):
        return dict(tracking_vr_5point_local=self.tracking_vr_5point_local.weight,
                    anti_shake_ang_vel=self.anti_shake_ang_vel,
                    motor_tn_serial=self.motor_tn_serial, motor_tn_parallel=self.motor_tn_parallel)


@dataclass
class TerminationCfg:
    root_height: float = 0.25
    root_tilt: float = 0.8
    height_soft_width: float = 0.02
    tilt_soft_width: float = 0.04


@dataclass
class RecoveryRewardsCfg:
    # Existing recovery_* environment fields continue to own recovery-specific
    # height_std, alignment, absolute fall thresholds and grace duration.
    height_weight: float = 0.5
    gravity_weight: float = 0.25  # multiplies (1 + gravity_dot), whose maximum is 2
    height_soft_width: float = 0.05
    tilt_soft_width: float = 0.05


@dataclass
class WorldErrorCfg:
    # Tangent groups: root xyz, rotation, v, omega, joint q, joint dq.
    training_floor: tuple[float, ...] = (0.003, 0.005, 0.02, 0.05, 0.003, 0.05)
    prediction_scales: tuple[float, ...] = (0.05, 0.1, 0.5, 1.0, 0.1, 2.0)


@dataclass
class SuperMimicMdpCfg:
    rewards: TrackingRewardsCfg = field(default_factory=TrackingRewardsCfg)
    sonic: SonicRewardsCfg = field(default_factory=SonicRewardsCfg)
    termination: TerminationCfg = field(default_factory=TerminationCfg)
    recovery: RecoveryRewardsCfg = field(default_factory=RecoveryRewardsCfg)
    world_error: WorldErrorCfg = field(default_factory=WorldErrorCfg)

    def validate(self):
        def finite(value, name):
            if is_dataclass(value):
                for item in fields(value):
                    finite(getattr(value, item.name), f"{name}.{item.name}")
            elif isinstance(value, (tuple, list)):
                for item in value:
                    finite(item, name)
            elif isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite numeric task configuration")
        finite(self, "mdp")
        if self.sonic.vr_revision not in (1, 2):
            raise ValueError("Unsupported SuperMimic VR reward revision")
        for group in (self.rewards, self.sonic):
            for item in fields(group):
                value = getattr(group, item.name)
                if isinstance(value, GaussianRewardCfg) and (value.std <= 0 or value.weight < 0):
                    raise ValueError(f"{item.name} requires std > 0 and weight >= 0")
        for name in ("action_rate_l2", "joint_limit"):
            if getattr(self.rewards, name) > 0:
                raise ValueError(f"{name} must be a nonpositive penalty")
        for name in ("anti_shake_ang_vel", "motor_tn_serial", "motor_tn_parallel"):
            if getattr(self.sonic, name) > 0:
                raise ValueError(f"{name} must be a nonpositive penalty")
        for group in (self.termination, self.recovery):
            if any(getattr(group, item.name) <= 0 for item in fields(group) if "weight" not in item.name):
                raise ValueError("Termination thresholds and smoothing widths must be positive")
        if min(self.recovery.height_weight, self.recovery.gravity_weight, self.sonic.anti_shake_threshold,
               self.sonic.lambda_soft, self.sonic.lambda_violation) < 0:
            raise ValueError("Reward magnitudes and speed threshold must be nonnegative")
        if min(self.sonic.soft_exponent, self.sonic.violation_exponent, self.sonic.utilization_cap) <= 0:
            raise ValueError("Motor penalty exponents and utilization cap must be positive")
        for values in (self.world_error.training_floor, self.world_error.prediction_scales):
            if len(values) != 6 or min(values) <= 0:
                raise ValueError("World error scales require six positive values")
        if self.positive_reward_sum() <= 0:
            raise ValueError("At least one tracking reward weight must be positive")
        return self

    def positive_reward_sum(self):
        return sum(getattr(self.rewards, item.name).weight for item in fields(self.rewards)
                   if isinstance(getattr(self.rewards, item.name), GaussianRewardCfg))

    def to_dict(self):
        result = asdict(self)
        # JSON, torch checkpoints and Hydra may use different sequence types.
        for key in result["world_error"]:
            result["world_error"][key] = list(result["world_error"][key])
        return result


def resolve_mdp_cfg(value=None, *, reward_configuration=None):
    """Copy and validate a config; reject unknown checkpoint/configuration keys."""
    if reward_configuration is not None:
        revision = reward_configuration.get("revision")
        if revision not in (1, 2):
            raise ValueError("Unsupported SuperMimic reward configuration revision")
        if value is None:
            # Pre-schema checkpoints carry the enabled reward set in this
            # smaller contract. Keep their original objective during playback.
            sonic = SonicRewardsCfg(vr_revision=revision)
            sonic.tracking_vr_5point_local.weight = 2.0 if revision == 2 else 3.0
            for name, weight in reward_configuration.get("weights", {}).items():
                if name not in sonic.weights():
                    raise ValueError(f"Unknown saved SONIC reward: {name}")
                term = getattr(sonic, name)
                if isinstance(term, GaussianRewardCfg):
                    term.weight = weight
                else:
                    setattr(sonic, name, weight)
            sonic.tracking_vr_5point_local.std = reward_configuration.get("local_std", 0.1)
            value = SuperMimicMdpCfg(sonic=sonic)
        elif isinstance(value, dict):
            value = deepcopy(value)
            value.setdefault("sonic", {}).setdefault("vr_revision", revision)
    if value is None:
        value = SuperMimicMdpCfg()
    if isinstance(value, dict):
        def update(target, source):
            known = {item.name for item in fields(target)}
            if set(source) - known:
                raise ValueError(f"Unknown MDP configuration fields: {sorted(set(source) - known)}")
            for key, entry in source.items():
                current = getattr(target, key)
                if is_dataclass(current):
                    if not isinstance(entry, dict):
                        raise ValueError(f"MDP {key} must be a configuration mapping")
                    update(current, entry)
                else:
                    setattr(target, key, tuple(entry) if isinstance(current, tuple) else entry)
            return target
        value = update(SuperMimicMdpCfg(), value)
    if not isinstance(value, SuperMimicMdpCfg):
        raise TypeError("mdp must be SuperMimicMdpCfg or a configuration mapping")
    if reward_configuration is not None and value.sonic.vr_revision != revision:
        raise ValueError("MDP and reward configuration disagree on VR reward revision")
    return deepcopy(value).validate()


def bind_world_error_scales(math_module, agent_cfg):
    """Keep the historical agent option as an alias, without ambiguous precedence."""
    default = WorldErrorCfg().prediction_scales
    task = tuple(math_module.mdp_cfg.world_error.prediction_scales)
    agent = tuple(agent_cfg.world_error_scales)
    if agent != default and task != default and agent != task:
        raise ValueError("Conflicting env.mdp.world_error.prediction_scales and agent.world_error_scales")
    resolved = agent if task == default else task
    math_module.mdp_cfg.world_error.prediction_scales = resolved
    agent_cfg.world_error_scales = resolved


def restore_mdp_configuration(env_cfg, contract, overrides=()):
    """Restore saved task math before constructing a play/evaluation environment."""
    cfg = resolve_mdp_cfg(contract.get("mdp_configuration"), reward_configuration=contract.get("reward_configuration"))
    current = resolve_mdp_cfg(getattr(env_cfg, "mdp", None))
    for token in overrides:
        path = token.lstrip("+").split("=", 1)[0]
        if not path.startswith("env.mdp."):
            continue
        names = path[len("env.mdp."):].split(".")
        source, target = current, cfg
        for name in names[:-1]:
            source, target = getattr(source, name), getattr(target, name)
        setattr(target, names[-1], deepcopy(getattr(source, names[-1])))
    env_cfg.mdp = cfg.validate()


def restore_reward_configuration(env_cfg, contract, overrides=()):
    """Use the checkpoint's reward set when playing/evaluating historical runs."""
    restore_mdp_configuration(env_cfg, contract, overrides)
    if not hasattr(env_cfg, "sonic_rewards"):
        return
    if any(token.lstrip("+").startswith("env.sonic_rewards=") for token in overrides):
        return
    saved = contract.get("reward_configuration")
    if saved is not None and saved.get("revision") not in (1, 2):
        raise ValueError("Unsupported SuperMimic reward configuration revision")
    env_cfg.sonic_rewards = saved is not None


DEFAULT_DYNAMICS_RANGES = {
    "mass": (0.9, 1.1),
    "torso_mass": (0.8, 1.3),
    "wrist_payload": (-0.2, 2.0),
    "armature": (0.9, 1.1),
    "wide_armature": (0.8, 1.2),
    "joint_friction": (1.0, 3.0),
}


@dataclass(frozen=True)
class RecoveryConfig:
    probability: float = 0.15
    grace_s: float = 3.0
    force: bool = False
    height_fraction: float = 0.6
    upright_min: float = 0.7
    align_height: float = 0.2
    align_gravity: float = 0.35
    height_std: float = 0.6
    ground_clearance: float = 0.01

    @classmethod
    def from_env(cls, cfg):
        defaults = cls()
        return cls(**{field.name: getattr(cfg, "recovery_" + field.name, getattr(defaults, field.name)) for field in fields(cls)})

    def __post_init__(self):
        for field in fields(self):
            if field.name != "force" and not math.isfinite(getattr(self, field.name)):
                raise ValueError(f"recovery_{field.name} must be finite")
        if not 0 <= self.probability <= 1:
            raise ValueError("recovery_probability must lie in [0, 1]")
        if self.grace_s < 0 or self.ground_clearance < 0:
            raise ValueError("Recovery grace and ground clearance must be nonnegative")
        if not -1 <= self.upright_min <= 1:
            raise ValueError("recovery_upright_min must lie in [-1, 1]")
        if min(self.height_fraction, self.align_height, self.align_gravity, self.height_std) <= 0:
            raise ValueError("Recovery height and alignment scales must be positive")

    def grace_steps(self, dt):
        if dt <= 0:
            raise ValueError("Recovery control dt must be positive")
        return round(self.grace_s / dt)


def restore_recovery_contract(env_cfg, contract, overrides=(), *, training_randomization=False):
    """Restore trained recovery mechanics while keeping normal playback upright.

    The reset distribution is a playback choice. A checkpoint trained with 15%
    fallen starts must not silently turn ordinary play/evaluation into recovery
    evaluation. ``env.recovery_force=true`` explicitly selects that benchmark.
    """
    trained_recovery = contract.get("fall_recovery", False)
    if bool(getattr(env_cfg, "fall_recovery", False)) != bool(trained_recovery):
        raise ValueError("Checkpoint and environment disagree on the dedicated fall-recovery task")
    if not trained_recovery:
        if "recovery" in contract:
            raise ValueError("Checkpoint contains recovery metadata without a dedicated fall-recovery task")
        return
    if not contract.get("passive_foot", False) or not getattr(env_cfg, "passive_foot", False):
        raise ValueError("A fall-recovery checkpoint requires its passive-foot environment")
    if "recovery" not in contract:
        raise ValueError("Fall-recovery checkpoint is missing its recovery configuration")
    saved = contract["recovery"]
    required = {field.name for field in fields(RecoveryConfig)}
    if not isinstance(saved, dict) or set(saved) != required:
        raise ValueError("Fall-recovery checkpoint must contain the complete recovery configuration")
    trained = RecoveryConfig(**saved)
    for field in fields(trained):
        name = field.name
        path = "env.recovery_" + name
        explicit = any(token.lstrip("+").startswith(path + "=") for token in overrides)
        if name in ("probability", "force"):
            if training_randomization and not explicit:
                setattr(env_cfg, "recovery_" + name, getattr(trained, name))
            continue
        expected = getattr(trained, name)
        if not explicit:
            setattr(env_cfg, "recovery_" + name, expected)
        if getattr(env_cfg, "recovery_" + name) != expected:
            raise ValueError(f"Playback {path} differs from the trained recovery contract")
    RecoveryConfig.from_env(env_cfg)

# Old checkpoints/config pickles continue to resolve the same public path.
RecoveryConfig.__module__ = __package__ + ".recovery"
