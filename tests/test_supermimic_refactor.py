"""Layer boundaries, task parameter propagation and historical checkpoint contracts."""

import copy
import importlib
import json
import pickle
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from test_supermimic import fixture
from test_supermimic_gmt_models import gmt_fixture
from test_supermimic_passive_export import passive_checkpoint_fixture
from whole_body_tracking.supermimic.exporter import load_actor
from whole_body_tracking.supermimic.learning.algorithm import SuperMimic
from whole_body_tracking.supermimic.mdp.state import TrackingMath
from whole_body_tracking.supermimic.runner import validate_contract
from whole_body_tracking.supermimic.task_config.mdp import (
    SuperMimicMdpCfg, bind_world_error_scales, resolve_mdp_cfg, restore_mdp_configuration,
)


@pytest.mark.parametrize('group,names', [
    ('learning', 'algorithm config models replay sampling gmt_algorithm gmt_config gmt_models gmt_replay '
                 'depth_algorithm depth_config depth_models'),
    ('mdp', 'state gmt_state geometry kinematics passive_kinematics sonic_rewards recovery reference '
            'gmt_randomization terrain terrain_reference depth_camera depth_geometry depth_odometry'),
])
def test_old_imports_are_identical_modules_including_private_names(group, names):
    for name in names.split():
        old = importlib.import_module('whole_body_tracking.supermimic.' + name)
        new = importlib.import_module(f'whole_body_tracking.supermimic.{group}.{name}')
        assert old is new
        assert Path(new.__file__).parent.name == group


def test_mdp_and_task_schema_imports_do_not_import_learning_or_simulator():
    code = '''
import sys
import types
from pathlib import Path
# The extension's existing top-level __init__ registers all Gym tasks. Isolate
# the subpackage to test its dependencies, as the headless depth tests do.
package = types.ModuleType('whole_body_tracking')
package.__path__ = [str(Path('source/whole_body_tracking/whole_body_tracking').resolve())]
sys.modules[package.__name__] = package
from whole_body_tracking.supermimic.mdp.state import TrackingMath
from whole_body_tracking.supermimic.mdp.recovery import RecoveryTrackingMath
from whole_body_tracking.supermimic.mdp.kinematics import A3UKinematics
from whole_body_tracking.supermimic.mdp.passive_kinematics import PassiveA3UKinematics
from whole_body_tracking.supermimic.task_config import SuperMimicMdpCfg
assert len(A3UKinematics().joint_names) == 29
assert len(PassiveA3UKinematics().joint_names) == 33
assert not any(name.startswith(('isaaclab', 'whole_body_tracking.tasks',
                               'whole_body_tracking.supermimic.learning')) for name in sys.modules)
'''
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr


def test_simulator_and_offline_fk_share_identical_coordinate_conventions():
    from whole_body_tracking.robots.a3u import JOINT_ORDER
    from whole_body_tracking.robots.a3u_names import (
        JOINT_ORDER as PURE_JOINT_ORDER, SIM_JOINT_ORDER as PURE_SIM_ORDER, TRACKED_BODY_NAMES,
    )
    from whole_body_tracking.robots.a3u_passive import SIM_JOINT_ORDER
    from whole_body_tracking.tasks.tracking.a3u_tracking_env_cfg import BODY_NAMES

    assert JOINT_ORDER is PURE_JOINT_ORDER
    assert BODY_NAMES is TRACKED_BODY_NAMES
    assert SIM_JOINT_ORDER == PURE_SIM_ORDER


def test_task_configs_serialize_and_apply_nested_mdp_overrides_independently():
    from whole_body_tracking.supermimic.protocol import TASKS
    from whole_body_tracking.utils.helpers import resolve_env_cfg_with_presets

    for task in TASKS:
        cfg, _ = resolve_env_cfg_with_presets(task, agent_cfg_entry_point='supermimic_cfg_entry_point')
        task_defaults = cfg.mdp.to_dict()
        cfg.from_dict({'mdp': {'rewards': {'motion_body_pos': {'weight': 2.5}},
                              'termination': {'root_height': .45}}})
        cfg.validate()
        cfg.mdp.validate()
        assert cfg.to_dict()['mdp']['rewards']['motion_body_pos']['weight'] == 2.5
        assert cfg.mdp.termination.root_height == .45
        fresh, _ = resolve_env_cfg_with_presets(task, agent_cfg_entry_point='supermimic_cfg_entry_point')
        assert fresh.mdp.to_dict() == task_defaults


def test_historical_pickled_agent_class_resolves_without_changing_defaults():
    # Protocol-0 GLOBAL encodes the old module path, as historical pickle files do.
    old = pickle.loads(b'cwhole_body_tracking.supermimic.gmt_config\nGmtSuperMimicCfg\n.')
    new = importlib.import_module('whole_body_tracking.supermimic.learning.gmt_config').GmtSuperMimicCfg
    assert old is new
    assert old().to_dict() == new().to_dict()


@pytest.mark.parametrize('old,new', [
    ('learning.depth_config', 'learning.config'),
    ('learning.gmt_config', 'learning.config'),
    ('task_config.recovery', 'task_config.mdp'),
    ('task_config.randomization', 'task_config.mdp'),
    ('gmt_contract', 'protocol'),
    ('asset_compat', 'protocol'),
    ('convergence', 'metrics'),
])
def test_consolidated_module_aliases_preserve_identity(old, new):
    prefix = 'whole_body_tracking.supermimic.'
    assert importlib.import_module(prefix + old) is importlib.import_module(prefix + new)


@pytest.mark.parametrize('path,name', [
    ('depth_config', 'DepthSuperMimicCfg'),
    ('gmt_config', 'GmtSuperMimicCfg'),
    ('gmt_config', 'GmtDepthSuperMimicCfg'),
    ('gmt_config', 'GmtFallRecoverySuperMimicCfg'),
    ('learning.depth_config', 'DepthSuperMimicCfg'),
    ('learning.gmt_config', 'GmtSuperMimicCfg'),
    ('learning.gmt_config', 'GmtDepthSuperMimicCfg'),
    ('learning.gmt_config', 'GmtFallRecoverySuperMimicCfg'),
    ('task_config.recovery', 'RecoveryConfig'),
    ('gmt_contract', 'snapshot_nominal_robot'),
    ('asset_compat', 'asset_hashes_match'),
    ('convergence', 'assess_convergence'),
])
def test_moved_public_objects_still_unpickle_from_old_paths(path, name):
    module_path = 'whole_body_tracking.supermimic.' + path
    historical = pickle.loads(f'c{module_path}\n{name}\n.'.encode())
    current = getattr(importlib.import_module(module_path), name)
    assert historical is current
    assert pickle.loads(pickle.dumps(current)) is current


def test_consolidated_helpers_and_configs_remain_stdlib_only():
    code = '''
import sys
import types
import importlib
from pathlib import Path
package = types.ModuleType('whole_body_tracking')
package.__path__ = [str(Path('source/whole_body_tracking/whole_body_tracking').resolve())]
sys.modules[package.__name__] = package
prefix = 'whole_body_tracking.supermimic.'
for name in ('asset_compat', 'gmt_contract', 'convergence', 'learning.gmt_config',
             'learning.depth_config', 'task_config.recovery', 'task_config.randomization'):
    importlib.import_module(prefix + name)
assert not any(name.split('.')[0] in ('torch', 'pxr', 'isaaclab', 'numpy') for name in sys.modules)
'''
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr


def rebuild(math, cfg):
    return type(math)(math.layout, math.default_q, math.lower, math.upper,
                      kinematics=math.kinematics, dt=math.dt, mdp_cfg=cfg)


@pytest.mark.parametrize('gmt', [False, True])
def test_task_rewards_scales_limits_and_normalization_apply_to_both_protocols(gmt):
    if gmt:
        original, _, state, context, _ = gmt_fixture()
    else:
        original, _, _, seed = fixture()
        state, context = seed['state'], seed['context']
    cfg = SuperMimicMdpCfg()
    cfg.rewards.motion_global_root_pos.weight = 2.0
    cfg.rewards.motion_global_root_pos.std = 0.6
    cfg.rewards.motion_body_lin_vel.std = 2.0
    cfg.rewards.action_rate_l2 = -0.4
    math = rebuild(original, cfg)
    q, dq, root, prev = math.layout.unpack(state)
    next_root = root.clone()
    next_root[:, 0] += .3
    next_root[:, 7] += .4
    next_state = math.layout.pack(q, dq, next_root, prev)
    action = torch.full_like(prev, .2)
    terms = math.reward_terms(state, action, next_state, state, context)
    expected_pos = math.dt * 2 * torch.exp(torch.tensor(-.3**2/.6**2))
    torch.testing.assert_close(terms['motion_global_root_pos'], expected_pos.expand(len(state)))
    torch.testing.assert_close(terms['action_rate_l2'], -.4 * math.dt * action.square().sum(-1))
    assert math.max_step_reward == 6.5 * math.dt
    # Construction snapshots the config; editing another task cannot change a live kernel.
    cfg.rewards.motion_global_root_pos.weight = 99
    assert math.mdp_cfg.rewards.motion_global_root_pos.weight == 2
    assert list(math.state_dict()) == list(original.state_dict())


def test_real_terminal_components_and_imagined_survival_share_task_thresholds():
    original, _, _, seed = fixture()
    cfg = SuperMimicMdpCfg()
    cfg.termination.root_height = .4
    cfg.termination.height_soft_width = .1
    cfg.termination.root_tilt = .6
    cfg.termination.tilt_soft_width = .2
    math = rebuild(original, cfg)
    state = seed['state']
    q, dq, root, prev = math.layout.unpack(state)
    root = root.clone()
    root[:, 2] += torch.tensor([.3, .5])
    moved = math.layout.pack(q, dq, root, prev)
    low, tilt = math.termination_components(moved, state)
    assert low.tolist() == [False, True]
    assert not tilt.any()
    assert torch.equal(math.terminated(moved, state), low | tilt)
    expected = torch.sigmoid((.4 - torch.tensor([.3, .5])) / .1) * torch.sigmoid(torch.tensor(.6/.2))
    torch.testing.assert_close(math.continuation(moved, state), expected)


def test_world_training_floor_and_legacy_diagnostic_alias():
    original, agent, _, _ = fixture()
    cfg = SuperMimicMdpCfg()
    cfg.world_error.training_floor = (.1, .2, .3, .4, .5, .6)
    cfg.world_error.prediction_scales = (.2,) * 6
    math = rebuild(original, cfg)
    expected = torch.cat([torch.full((size,), scale) for size, scale in
                          zip((3, 3, 3, 3, 29, 29), cfg.world_error.training_floor)])
    torch.testing.assert_close(math.error_floor, expected)
    algorithm = SuperMimic(math, agent)
    assert tuple(algorithm.cfg.world_error_scales) == (.2,) * 6
    agent.world_error_scales = (.3,) * 6
    with pytest.raises(ValueError, match='Conflicting'):
        bind_world_error_scales(math, agent)
    default_math = rebuild(original, SuperMimicMdpCfg())
    bind_world_error_scales(default_math, agent)
    assert default_math.mdp_cfg.world_error.prediction_scales == (.3,) * 6


@pytest.mark.parametrize('change', [
    {'termination': {'root_height': 0}},
    {'rewards': {'motion_body_pos': {'std': -1}}},
    {'rewards': {'action_rate_l2': 1}},
    {'world_error': {'training_floor': [1, 2]}},
    {'sonic': {'lambda_violation': float('nan')}},
    {'unknown': 1},
])
def test_invalid_task_math_fails_before_training(change):
    with pytest.raises((ValueError, TypeError)):
        resolve_mdp_cfg(change)


def test_checkpoint_contract_defaults_and_changed_objective_rejection():
    historical = {'task': 'test', 'step_dt': .02}
    current = dict(historical, mdp_configuration=SuperMimicMdpCfg().to_dict())
    validate_contract(current, historical)
    validate_contract(historical, current)
    # JSON and dataclass tuple forms represent the same protocol.
    validate_contract(current, dict(historical, mdp_configuration=asdict(SuperMimicMdpCfg())))
    changed = copy.deepcopy(current)
    changed['mdp_configuration']['termination']['root_height'] = .5
    with pytest.raises(ValueError, match='mdp_configuration'):
        validate_contract(changed, historical)
    changed = copy.deepcopy(current)
    changed['mdp_configuration']['world_error']['training_floor'][0] = .1
    with pytest.raises(ValueError, match='mdp_configuration'):
        validate_contract(changed, historical)


def test_play_restores_saved_math_and_preserves_only_explicit_overrides():
    saved = SuperMimicMdpCfg()
    saved.rewards.motion_body_pos.weight = 2
    saved.termination.root_height = .5
    env = SimpleNamespace(mdp=SuperMimicMdpCfg())
    env.mdp.termination.root_tilt = .9
    restore_mdp_configuration(env, {'mdp_configuration': saved.to_dict()}, ['env.mdp.termination.root_tilt=0.9'])
    assert env.mdp.rewards.motion_body_pos.weight == 2
    assert env.mdp.termination.root_height == .5
    assert env.mdp.termination.root_tilt == .9
    restore_mdp_configuration(env, {})
    assert env.mdp.to_dict() == SuperMimicMdpCfg().to_dict()


@pytest.mark.parametrize('recovery', [False, True])
def test_old_and_new_checkpoint_actor_outputs_and_keys_survive_refactor(tmp_path, recovery):
    checkpoint = tmp_path / 'model.pt'
    payload, actor = passive_checkpoint_fixture(checkpoint, fall_recovery=recovery)
    _, old_actor, _ = load_actor(checkpoint)
    cfg = SuperMimicMdpCfg()
    cfg.rewards.motion_body_pos.weight = 2
    cfg.termination.root_height = .5
    payload['contract']['mdp_configuration'] = json.loads(json.dumps(cfg.to_dict()))
    torch.save(payload, checkpoint)
    _, new_actor, math = load_actor(checkpoint)
    assert math.mdp_cfg.to_dict() == cfg.to_dict()
    history, command = torch.randn(2, 10, 93), torch.randn(2, 640)
    with torch.no_grad():
        expected = actor(history, command)
        torch.testing.assert_close(old_actor(history, command), expected, rtol=0, atol=0)
        torch.testing.assert_close(new_actor(history, command), expected, rtol=0, atol=0)
    assert list(actor.state_dict()) == list(new_actor.state_dict())


def test_flat_to_depth_initialization_accepts_old_and_new_math_metadata(tmp_path):
    from dataclasses import fields
    from test_supermimic_depth_algorithm import fixture as depth_fixture
    from whole_body_tracking.supermimic.learning.config import SuperMimicCfg

    target, _, _ = depth_fixture()
    cfg = SuperMimicCfg(**{item.name: getattr(target.cfg, item.name) for item in fields(SuperMimicCfg)})
    source = SuperMimic(target.math, cfg)
    contract = dict(task='Tracking-Flat-A3U-SuperMimic-v0', asset_hash=target.math.kinematics.asset_hash)
    payload = dict(format_version=2, config=cfg.to_dict(), contract=contract, algorithm=source.state_dict())
    checkpoint = tmp_path / 'flat.pt'
    torch.save(payload, checkpoint)
    target.initialize_flat(checkpoint, dict(contract))
    payload['contract'] = dict(contract, mdp_configuration=SuperMimicMdpCfg().to_dict())
    torch.save(payload, checkpoint)
    target.initialize_flat(checkpoint, dict(contract))
    payload['contract']['mdp_configuration']['world_error']['training_floor'][0] = .2
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match='contract mismatch'):
        target.initialize_flat(checkpoint, dict(contract))


def test_custom_reward_and_continuation_compile_with_input_gradients():
    original, _, state, context, _ = gmt_fixture()
    cfg = SuperMimicMdpCfg()
    cfg.rewards.motion_global_root_pos.std = .5
    cfg.sonic.tracking_vr_5point_local.weight = 1.5
    cfg.termination.height_soft_width = .03
    math = rebuild(original, cfg)
    math.configure_sonic_rewards(torch.full((29,), 80.), torch.full((29,), 3.), torch.full((29,), .3))
    assert math.max_step_reward == .13
    action = torch.full((len(state), 29), .05, requires_grad=True)
    moved = (state + torch.randn_like(state)*.01).requires_grad_()
    compiled = torch.compile(math.reward_terms, backend='aot_eager', fullgraph=True)
    actual = compiled(state, action, moved, state, context)
    expected = math.reward_terms(state, action, moved, state, context)
    torch.testing.assert_close(actual, expected)
    eager_grad = torch.autograd.grad(sum(expected.values()).sum(), (action, moved), retain_graph=True)
    compiled_grad = torch.autograd.grad(sum(actual.values()).sum(), (action, moved))
    for left, right in zip(eager_grad, compiled_grad):
        torch.testing.assert_close(left, right)
        assert torch.isfinite(right).all()
    continuation = torch.compile(math.continuation, backend='aot_eager', fullgraph=True)
    torch.testing.assert_close(continuation(moved, state), math.continuation(moved, state))
