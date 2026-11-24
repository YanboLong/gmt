r"""用途：
The native admission sampler needs no simulator and no trajectory payload.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_native_motion_sampler.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    tmp_path：pytest 为每个用例创建并隔离的临时目录；无需命令行传入。
    分布式用例使用 CPU/Gloo 子进程，需要允许本机 socket；不启动 DLC。
"""

import datetime

import pytest
import torch

from whole_body_tracking.utils.native_motion_sampler import NativeMotionSampler


def catalogue(lengths, datasets=None):
    datasets = datasets or [0] * len(lengths)
    return {
        "schema": "gmt-motion-index-v1", "root": ".",
        "datasets": [{"name": f"v{i}", "weight": 1.0} for i in range(max(datasets) + 1)],
        "motions": [{"path": f"v{dataset}/{i}.npz", "frames": length,
                     "fps": 50.0, "size_bytes": 100, "dataset": dataset}
                    for i, (length, dataset) in enumerate(zip(lengths, datasets, strict=True))],
    }


def test_packed_bins_visits_and_real_failures():
    sampler = NativeMotionSampler(catalogue([51, 100, 1]), bin_frames=50)
    assert sampler.bin_counts.tolist() == [2, 2, 1]
    assert sampler.bin_offsets.tolist() == [0, 2, 4, 5]
    assert sampler.bin_lengths.tolist() == [50, 1, 50, 50, 1]
    assert sampler.bin_motion_ids.numel() == 5  # Not the 152 frames in the catalogue.
    sampler.update([0, 0, 0, 1, 2], [0, 49, 50, 99, 0], [False, True, False, False, True])
    torch.testing.assert_close(sampler.visits, torch.tensor([1.04, 2., 1., 1.02, 2.]))
    torch.testing.assert_close(sampler.failures, torch.tensor([2., 1., 1., 1., 2.]))
    # Motion completion is not a failure; a frame advanced past the end belongs
    # to its final real bin and cannot leak into the next clip.
    sampler.update([0], [51], [False])
    assert sampler.visits[1] == 3
    assert sampler.failures[1] == 1
    before = sampler.state_dict()
    sampler.update([], [], [])
    torch.testing.assert_close(sampler.visits, before["visits"])
    with pytest.raises(ValueError, match="matching shapes"):
        sampler.update([0, 1], [0], [False])
    with pytest.raises(ValueError, match="outside"):
        sampler.update([-1], [0], [False])


def test_motion_scores_match_explicit_s0_formula_and_length_prior():
    sampler = NativeMotionSampler(catalogue([100, 50, 70]), uniform_ratio=.1, failure_cap=2)
    sampler.visits.copy_(torch.tensor([3., 6., 10., 1., 4.]))
    sampler.failures.copy_(torch.tensor([2., 1., 0., 90., 3.]))
    # A literal tiny-loop reference is independent from the packed implementation.
    rates = [2 / 3, 1 / 6, 0., 90., 3 / 4]
    cap = sum(rates) / len(rates) * 2
    rates = [min(value, cap) for value in rates]
    lengths, owners, peers = [50, 50, 50, 50, 20], [0, 0, 1, 2, 2], [2, 2, 1, 2, 2]
    scores = [0., 0., 0.]
    for rate, length, owner, peer_count in zip(rates, lengths, owners, peers, strict=True):
        scores[owner] += (.9 * rate / sum(rates) + .1 / len(rates)) * length / (sum(lengths) / 5) / peer_count
    expected = torch.tensor(scores)
    expected /= expected.sum()
    torch.testing.assert_close(sampler.motion_scores(), expected)
    # Equal difficulty and equal full-bin lengths give equal MOTION prior,
    # regardless of a clip being 1 second or 10 seconds long.
    equal = NativeMotionSampler(catalogue([50, 500, 100]))
    torch.testing.assert_close(equal.motion_scores(), torch.full((3,), 1 / 3))
    equal.failures.zero_()
    torch.testing.assert_close(equal.motion_scores(), torch.full((3,), 1 / 3))


def test_with_replacement_multiplicity_order_and_frame_bound():
    data = catalogue([10, 20, 30, 40, 50], datasets=[1, 0, 1, 0, 1])
    sampler = NativeMotionSampler(data, max_motions=4, max_frames=100, seed=2)
    assert sampler.slot_count == 2  # Two longest fit; any three need 120 frames.
    assert not sampler.full_resident
    for epoch in range(30):
        selection = sampler.draw(torch.ones(5), epoch=epoch)
        assert selection.slot_count == 2
        assert sum(selection.multiplicities) == 2
        assert selection.resident_frames <= 100
        assert selection.global_indices == tuple(sorted(selection.global_indices, key=lambda i: (data["motions"][i]["dataset"], i)))
        assert len(selection.global_indices) == len(set(selection.global_indices))
    repeated = sampler.draw(torch.tensor([0., 0., 1., 0., 0.]), epoch=31)
    assert repeated.global_indices == (2,)
    assert repeated.multiplicities == (2,)
    assert repeated.resident_frames == 30
    with pytest.raises(ValueError, match="longest"):
        NativeMotionSampler(data, max_frames=49)
    with pytest.raises(ValueError, match="positive total"):
        sampler.draw(torch.zeros(5))
    with pytest.raises(ValueError, match="every catalogue"):
        sampler.draw(torch.ones(4))


def test_full_resident_library_stays_complete_without_rng_consumption():
    sampler = NativeMotionSampler(catalogue([10, 20, 30]), max_motions=10, max_frames=60)
    assert sampler.full_resident
    state = sampler.generator.get_state().clone()
    for epoch in range(4):
        selection = sampler.draw(torch.tensor([1., 0., 0.]), epoch)
        assert selection.global_indices == (0, 1, 2)
        assert selection.multiplicities == (1, 1, 1)
        assert selection.full_resident
    assert torch.equal(state, sampler.generator.get_state())


def test_checkpoint_reproduces_next_pool_and_preserves_rank_independence():
    data = catalogue([50] * 30)
    source = NativeMotionSampler(data, seed=17, rank=1, max_motions=10)
    source.update([2, 4, 4], [0, 2, 20], [True, False, True])
    source.draw(source.motion_scores())
    state = source.state_dict()
    expected = source.draw(source.motion_scores(), epoch=1)
    restored = NativeMotionSampler(data, seed=17, rank=1, max_motions=10)
    restored.load_state_dict(state)
    assert restored.draw(restored.motion_scores(), epoch=1) == expected
    torch.testing.assert_close(restored.visits, source.visits)
    torch.testing.assert_close(restored.failures, source.failures)
    other_rank = NativeMotionSampler(data, seed=17, rank=0, max_motions=10)
    with pytest.raises(ValueError, match="configuration differs"):
        other_rank.load_state_dict(state)
    assert other_rank.draw(other_rank.motion_scores()).global_indices != expected.global_indices
    changed_data = NativeMotionSampler(catalogue([50] * 31), seed=17, rank=1, max_motions=10)
    with pytest.raises(ValueError, match="configuration differs"):
        changed_data.load_state_dict(state)
    bad = dict(state, visits=torch.zeros_like(state["visits"]))
    with pytest.raises(ValueError, match="invalid"):
        restored.load_state_dict(bad)


def _sync_worker(rank, rendezvous, result):
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2,
                            timeout=datetime.timedelta(seconds=20))
    try:
        sampler = NativeMotionSampler(catalogue([50, 100]), rank=rank, max_motions=1)
        # Two processes hit different bins. Averaging retains the shared prior
        # exactly once, including when sync runs again without new observations.
        sampler.update([rank], [0], [rank == 1])
        with torch.inference_mode():
            sampler.synchronize()
        torch.testing.assert_close(sampler.visits, torch.tensor([1.01, 1.01, 1.]))
        torch.testing.assert_close(sampler.failures, torch.tensor([1., 1.5, 1.]))
        previous = sampler.state_dict()
        with torch.inference_mode():
            sampler.synchronize()
        torch.testing.assert_close(sampler.visits, previous["visits"])
        torch.testing.assert_close(sampler.failures, previous["failures"])
        sampler.update([0], [1], [False])
        sampler.synchronize()
        torch.testing.assert_close(sampler.visits, torch.tensor([1.03, 1.01, 1.]))
        torch.testing.assert_close(sampler.failures, previous["failures"])
        torch.save(sampler.motion_scores(), str(result) + str(rank))
    finally:
        dist.destroy_process_group()


def test_two_rank_counter_average_does_not_multiply_shared_history(tmp_path):
    import torch.multiprocessing as mp

    context = mp.get_context("spawn")
    workers = [context.Process(target=_sync_worker, args=(rank, tmp_path / "gloo", tmp_path / "scores")) for rank in range(2)]
    try:
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(35)
            assert not worker.is_alive(), "Native sampler synchronization deadlocked"
            assert worker.exitcode == 0
        torch.testing.assert_close(torch.load(tmp_path / "scores0", weights_only=True),
                                   torch.load(tmp_path / "scores1", weights_only=True))
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
                worker.join(5)
