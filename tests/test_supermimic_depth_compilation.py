r"""用途：
Full-graph depth collection/perception kernels retain eager model contracts.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_supermimic_depth_compilation.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    本文件无专用命令行参数；测试中的固定输入、随机种子和阈值由用例定义。
"""

import copy
import unittest

import torch
from test_supermimic_depth_algorithm import fixture, module
from test_supermimic_gmt_algorithm import algorithm_fixture


class DepthCompilationTests(unittest.TestCase):
    def test_odometry_fullgraph_matches_eager_across_frames_and_resets_without_privileged_inputs(self):
        odometry_type = module("mdp.depth_odometry").DepthOdometry
        quat_exp = module("mdp.geometry").quat_exp
        for gmt in (False, True):
            with self.subTest(gmt=gmt):
                torch.manual_seed(420)
                algorithm, replay, _ = algorithm_fixture(depth=True) if gmt else fixture()
                state = replay.seeds(2, algorithm.cfg.history_length, "cpu")["state"]
                eager = odometry_type(algorithm.math, 2, 0.02)
                compiled = copy.deepcopy(eager)
                update = torch.compile(compiled.update, backend="aot_eager", fullgraph=True)
                frames = ([1, 1], [1, 1], [2, 1], [2, 1], [2, 3])
                resets = (None, None, [False, False], [False, True], [True, False])
                for step, (frame, reset) in enumerate(zip(frames, resets, strict=True)):
                    q, dq, root, _ = algorithm.math.layout.unpack(state)
                    q.add_(0.005)
                    dq.fill_(0.2)
                    root[:, 3:7] = quat_exp(torch.tensor([[0.02, 0.01, step * 0.1], [-0.01, 0.03, -step * 0.2]]))
                    root[:, 10:13] = torch.tensor([[0.1, 0.2, 0.3], [-0.2, 0.1, 0.4]])
                    changed = state.clone()
                    changed_root = algorithm.math.layout.unpack(changed)[2]
                    changed_root[:, :3] = torch.nan
                    changed_root[:, 7:10] = torch.nan
                    reset = None if reset is None else torch.tensor(reset)
                    expected = eager.update(state, torch.tensor(frame), reset)
                    result = update(changed, torch.tensor(frame), reset)
                    self.assertTrue(torch.isfinite(result).all())
                    torch.testing.assert_close(result, expected)
                    for name in ("position", "capture_heading", "last_frame", "last_velocity", "stance_weights"):
                        torch.testing.assert_close(getattr(compiled, name), getattr(eager, name))
            torch._dynamo.reset()

    def test_collection_normalization_and_perception_match_without_checkpoint_wrappers(self):
        for gmt in (False, True):
            with self.subTest(gmt=gmt):
                torch.manual_seed(619)
                eager, replay, bank = algorithm_fixture(depth=True) if gmt else fixture()
                compiled = copy.deepcopy(eager)
                compiled.cfg.compile_kernels = True
                compiled.cfg.compile_backend = "aot_eager"
                compiled.configure_kernels()
                seed = replay.seeds(2, eager.cfg.history_length, "cpu")
                eager.prepare_seed(seed, bank)
                reference, _ = eager.raw_references(
                    bank, seed["motion"], seed["frame"], eager.cfg.future_frames + 1, seed["reference_origin"]
                )
                args = seed["state"], seed["history"], reference, seed["depth_map"], seed["query_pose"]
                torch.testing.assert_close(compiled._collect_action(*args), eager.collect_action(*args))
                for norm_name in ("obs_norm", "goal_norm"):
                    for key, value in getattr(eager.actor, norm_name).state_dict().items():
                        torch.testing.assert_close(getattr(compiled.actor, norm_name).state_dict()[key], value)
                window = replay.windows(2, eager.cfg.world_window, "cpu")
                transition = {key: value[:, 0] for key, value in window.items()}
                eager.observe_transition(transition)
                compiled._observe_transition(transition)
                for key, value in eager.world.state_dict().items():
                    torch.testing.assert_close(compiled.world.state_dict()[key], value)

                projected, pose, ids = seed["depth_map"], seed["map_pose"], seed["terrain_id"]
                torch.testing.assert_close(compiled._perception_forward(projected), eager.perception_forward(projected))
                expected_loss, expected_known = eager.perception_loss(projected, pose, ids)
                loss, known = compiled._perception_loss(projected, pose, ids)
                torch.testing.assert_close(loss, expected_loss)
                torch.testing.assert_close(known, expected_known)
                expected_loss.backward()
                loss.backward()
                for expected, actual in zip(
                    eager.perception.parameters(), compiled.perception.parameters(), strict=True
                ):
                    torch.testing.assert_close(actual.grad, expected.grad)
                    self.assertTrue(torch.isfinite(actual.grad).all())
                for name in ("actor", "world", "critic", "perception"):
                    keys = tuple(getattr(compiled, name).state_dict())
                    self.assertEqual(keys, tuple(getattr(eager, name).state_dict()))
                    self.assertFalse(any("_orig_mod" in key for key in keys))
            torch._dynamo.reset()


if __name__ == "__main__":
    unittest.main()
