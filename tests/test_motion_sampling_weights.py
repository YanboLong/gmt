r"""用途：
Probability contracts for source/directory/whole-clip category sampling.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_motion_sampling_weights.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    本文件无专用命令行参数；测试中的固定输入、随机种子和阈值由用例定义。
"""

import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import torch
import yaml


MODULE = Path(__file__).resolve().parents[1] / "source/whole_body_tracking/whole_body_tracking/utils/motion_sampling_weights.py"
spec = importlib.util.spec_from_file_location("motion_sampling_weights", MODULE)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
SamplingWeights = module.SamplingWeights


class MotionSamplingWeightsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.catalogue = {
            "datasets": [{"name": f"v{i}", "weight": 1} for i in range(1, 5)],
            "motions": [
                {"path": "v1/xsens/a.npz", "dataset": 0, "frames": 100, "fps": 50., "size_bytes": 1000},
                {"path": "v1/xsens/nested/b.npz", "dataset": 0, "frames": 100, "fps": 50., "size_bytes": 1001},
                {"path": "v1/other/c.npz", "dataset": 0, "frames": 100, "fps": 50., "size_bytes": 1002},
                *[{"path": f"v{i}/a.npz", "dataset": i - 1, "frames": 100, "fps": 50., "size_bytes": 1000 + i}
                  for i in range(2, 5)],
            ],
        }

    def configured(self, config, catalogue=None):
        path = self.root / "weights.yaml"
        path.write_text(yaml.safe_dump(config))
        return SamplingWeights(catalogue or self.catalogue, path)

    def manifest(self, fractions):
        rows = []
        for i, motion in enumerate(self.catalogue["motions"]):
            counts = dict.fromkeys(module.CATEGORIES, 0)
            counts.update(fractions[i] if i < len(fractions) else {"standing": 100})
            rows.append({**motion, "frames_by_class": counts, "status": "ok"})
        path = self.root / "classes.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return path

    def test_default_preserves_within_source_scores_and_equal_versions(self):
        sampler = SamplingWeights(self.catalogue)
        actual = sampler.apply(torch.tensor([1., 2., 7., 100., .01, 9.]))
        torch.testing.assert_close(actual, torch.tensor([.025, .05, .175, .25, .25, .25]))
        self.assertEqual(sampler.diagnostics(torch.ones(6))["missing_sources"], [])

    def test_unspecified_catalogue_weights_use_full_source_frame_priors(self):
        catalogue = copy.deepcopy(self.catalogue)
        for source in catalogue["datasets"]:
            source["weight"] = None
        sampler = SamplingWeights(catalogue)
        torch.testing.assert_close(sampler.apply(torch.ones(6)), torch.ones(6) / 6)

    def test_yaml_dataset_weights_override_index_without_mutating_it(self):
        catalogue = copy.deepcopy(self.catalogue)
        for source in catalogue["datasets"]:
            source["weight"] = None
        before = copy.deepcopy(catalogue)
        sampler = self.configured({"dataset_weights": {"v1": 3, "v2": 1, "v3": 1, "v4": 1}}, catalogue)
        actual = sampler.apply(torch.tensor([1., 2., 7., 100., .01, 9.]))
        torch.testing.assert_close(actual, torch.tensor([.05, .1, .35, 1 / 6, 1 / 6, 1 / 6]))
        self.assertEqual(sampler.dataset_prior_weights, (3., 1., 1., 1.))
        self.assertEqual(catalogue, before)
        self.assertEqual(sampler.diagnostics(torch.ones(6))["sources"]["v1"]["target"], .5)

    def test_yaml_versions_directories_categories_and_partial_pool_compose(self):
        self.manifest([{"walk": 100}, {"kneel": 100}, {"standing": 100}])
        sampler = self.configured({
            "dataset_weights": {"v1": 3, "v2": 1, "v3": 1, "v4": 1},
            "directory_weights": {"v1": {"xsens": 3, "__other__": 1}},
            "category_weights": {"walk": 3, "kneel": 1}, "category_manifest": "classes.jsonl",
        })
        actual = sampler.apply(torch.ones(6))
        torch.testing.assert_close(actual[:3], torch.tensor([.5 * .75 * .75, .5 * .75 * .25, .5 * .25]))
        torch.testing.assert_close(sampler.apply(torch.ones(2), [2, 4]), torch.tensor([.75, .25]))

    def test_same_effective_weights_have_same_sampling_digest_and_probabilities(self):
        catalogue = copy.deepcopy(self.catalogue)
        for source in catalogue["datasets"]:
            source["weight"] = 1.0
        legacy = SamplingWeights(catalogue)
        for source in catalogue["datasets"]:
            source["weight"] = None
        external = self.configured({"dataset_weights": {f"v{i}": 1 for i in range(1, 5)}}, catalogue)
        self.assertEqual(legacy.config_digest, external.config_digest)
        torch.testing.assert_close(legacy.apply(torch.arange(1., 7.)), external.apply(torch.arange(1., 7.)))
        changed = self.configured({"dataset_weights": {"v1": 2, "v2": 1, "v3": 1, "v4": 1}}, catalogue)
        self.assertNotEqual(changed.config_digest, external.config_digest)

    def test_dataset_weights_fail_on_partial_unknown_or_invalid_values(self):
        weights = {f"v{i}": 1 for i in range(1, 5)}
        cases = [{}, {"v1": 1}, {**weights, "v5": 1}, []]
        cases += [{**weights, "v1": invalid} for invalid in (0, -1, True, None, float("nan"), float("inf"))]
        for invalid in cases:
            with self.subTest(weights=invalid), self.assertRaises(ValueError):
                self.configured({"dataset_weights": invalid})

    def test_directory_target_ignores_changed_difficulty_between_buckets(self):
        sampler = self.configured({"directory_weights": {"v1": {"xsens": 3, "__other__": 1}}})
        actual = sampler.apply(torch.tensor([1., 2., 1000., 1., 1., 1.]))
        torch.testing.assert_close(actual, torch.tensor([.0625, .125, .0625, .25, .25, .25]))

    def test_unspecified_directory_remainder_is_retained(self):
        sampler = self.configured({"directory_weights": {"v1": {"xsens": 1}}})
        actual = sampler.apply(torch.ones(6))
        torch.testing.assert_close(actual[:3], torch.tensor([.0625, .0625, .125]))

    def test_nested_directory_rules_are_disjoint_longest_prefix(self):
        sampler = self.configured({"directory_weights": {"v1": {"xsens": 1, "xsens/nested": 2}}})
        actual = sampler.apply(torch.ones(6))
        torch.testing.assert_close(actual[:3], torch.tensor([.0625, .125, .0625]))

    def test_pool_missing_sources_and_directories_are_reported(self):
        sampler = self.configured({"directory_weights": {"v1": {"xsens": 3}}})
        ids = [2, 4]
        actual = sampler.apply(torch.ones(2), ids)
        torch.testing.assert_close(actual, torch.tensor([.5, .5]))
        report = sampler.diagnostics(torch.ones(2), ids)
        self.assertEqual(report["missing_sources"], ["v2", "v4"])
        self.assertIn("v1/xsens", report["missing_directories"])

    def test_categories_mix_whole_clips_by_fraction(self):
        self.manifest([{"walk": 100}, {"walk": 50, "kneel": 50}, {"kneel": 100}])
        sampler = self.configured({"category_weights": {"walk": 3, "kneel": 1}, "category_manifest": "classes.jsonl"})
        actual = sampler.apply(torch.ones(6))
        # Walk branch [2/3, 1/3, 0] at 3/4; kneel [0, 1/3, 2/3] at 1/4.
        torch.testing.assert_close(actual[:3], torch.tensor([.5, 1 / 3, 1 / 6]) * .25)
        report = sampler.diagnostics(torch.ones(6))
        self.assertEqual(report["categories"]["v1/__all__"]["conditional_targets"]["walk"], .75)
        self.assertIn("walk", report["categories"]["v2/__all__"]["missing"])

    def test_category_remainder_combines_unlisted_classes(self):
        self.manifest([{"walk": 100}, {"run": 100}, {"unknown": 100}])
        sampler = self.configured({"category_weights": {"walk": 1}, "category_manifest": "classes.jsonl"})
        actual = sampler.apply(torch.ones(6))
        torch.testing.assert_close(actual[:3], torch.tensor([.125, .0625, .0625]))

    def test_directory_and_category_shares_are_conditional(self):
        self.manifest([{"walk": 100}, {"kneel": 100}, {"standing": 100}])
        sampler = self.configured({"directory_weights": {"v1": {"xsens": 3, "__other__": 1}},
                                   "category_weights": {"walk": 3, "kneel": 1}, "category_manifest": "classes.jsonl"})
        actual = sampler.apply(torch.ones(6))
        torch.testing.assert_close(actual[:3], torch.tensor([.25 * .75 * .75, .25 * .75 * .25, .25 * .25]))

    def test_duplicate_ids_and_multiplicity_are_not_applied_twice(self):
        sampler = SamplingWeights(self.catalogue)
        duplicated = sampler.apply(torch.ones(4), [0, 0, 1, 3])
        unique = sampler.apply(torch.tensor([2., 1., 1.]), [0, 1, 3])
        torch.testing.assert_close(torch.stack((duplicated[:2].sum(), duplicated[2], duplicated[3])), unique)

    def test_zero_branch_scores_have_finite_fallback(self):
        sampler = SamplingWeights(self.catalogue)
        actual = sampler.apply(torch.tensor([0., 0., 0., 1., 2., 3.]))
        torch.testing.assert_close(actual, torch.tensor([1 / 12, 1 / 12, 1 / 12, .25, .25, .25]))
        self.manifest([{"walk": 100}, {"kneel": 100}, {"standing": 100}])
        sampler = self.configured({"category_weights": {"walk": 1, "kneel": 1}, "category_manifest": "classes.jsonl"})
        actual = sampler.apply(torch.tensor([0., 0., 1., 1., 1., 1.]))
        torch.testing.assert_close(actual[:3], torch.tensor([1 / 12] * 3))

    def test_config_digest_ignores_mount_and_yaml_location(self):
        first = self.configured({"directory_weights": {"v1": {"xsens": 1}}})
        moved = copy.deepcopy(self.catalogue)
        moved["root"] = "/another/mount"
        second = self.configured({"directory_weights": {"v1": {"xsens": 1}}}, moved)
        self.assertEqual(first.config_digest, second.config_digest)
        changed = self.configured({"directory_weights": {"v1": {"xsens": 2}}})
        self.assertNotEqual(first.config_digest, changed.config_digest)

    def test_invalid_config_and_classification_fail_explicitly(self):
        for config in [{"version_weights": {}}, {"directory_weights": {"unknown": {"x": 1}}},
                       {"directory_weights": {"v1": {"missing": 1}}},
                       {"directory_weights": {"v1": {"../xsens": 1}}},
                       {"category_weights": {"walk": 0}}, {"category_weights": {"walking": 1}},
                       {"category_weights": {"walk": 1}}]:
            with self.subTest(config=config), self.assertRaises(ValueError):
                self.configured(config)
        path = self.manifest([{"walk": 100}])
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[0]["size_bytes"] += 1
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        with self.assertRaisesRegex(ValueError, "stale"):
            self.configured({"category_weights": {"walk": 1}, "category_manifest": "classes.jsonl"})

    def test_scores_and_indices_are_validated(self):
        sampler = SamplingWeights(self.catalogue)
        for scores, ids in [(torch.tensor([-1.]), [0]), (torch.tensor([float("nan")]), [0]),
                            (torch.ones(1), [6]), (torch.ones(1), None), (torch.zeros(0), [])]:
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                sampler.apply(scores, ids)


if __name__ == "__main__":
    unittest.main()
