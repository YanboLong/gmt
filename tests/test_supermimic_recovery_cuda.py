r"""用途：
Optional CUDA learner smoke test; no Kit or simulator process is launched.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_supermimic_recovery_cuda.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    条件跳过说明：CUDA learner validation requires a GPU。
"""

import math

import pytest
import torch

from test_supermimic_recovery import fixture
from whole_body_tracking.supermimic.learning.gmt_algorithm import GmtSuperMimic
from whole_body_tracking.supermimic.learning.config import GmtSuperMimicCfg
from whole_body_tracking.supermimic.learning.gmt_replay import GmtReplayBuffer


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA learner validation requires a GPU")
def test_passive_recovery_inductor_bf16_online_updates():
    torch.manual_seed(72)
    tracking, state, context = fixture(4)
    tracking = tracking.cuda()
    state, context = state.cuda(), context.cuda()
    cfg = GmtSuperMimicCfg(
        device="cuda:0", world_hidden=(64, 64), encoder_hidden=(64,), decoder_hidden=(64,),
        critic_hidden=(32,), horizon=4, world_window=2, world_batch_size=4,
        imagination_batch_size=4, world_batches=1, critic_epochs=1, critic_minibatches=1,
        compile_kernels=True, compile_backend="inductor", amp_dtype="bf16", replay_steps=32,
    )
    algorithm = GmtSuperMimic(tracking, cfg, push_enabled=False)
    replay = GmtReplayBuffer(
        cfg.replay_steps, 4, "cuda:0", layout=tracking.layout,
        extra_fields=("recovering", "episode_step", "physics_valid"),
    )

    class Bank:
        lengths = torch.tensor([1000], device="cuda")

        def frames(self, motion, frame, count):
            value = state[0].expand(*frame.shape, count, -1).clone()
            phase = frame[..., None] + torch.arange(count, device=frame.device)
            value[..., 0] += 0.001 * phase
            return value, phase < self.lengths[motion][..., None]

    bank = Bank()
    for step in range(20):
        current = state.clone()
        current[:, 0] += 0.001 * step
        destination = current.clone()
        destination[:, 0] += 0.001
        action = torch.randn(4, 29, device="cuda") * 0.05
        destination[:, tracking.layout.physical_dim:] = action
        invalid = torch.arange(4, device="cuda") == (0 if step == 6 else -1)
        transition = dict(
            state=current, next_state=destination, action=action, context=context,
            reward=torch.zeros(4, device="cuda"), terminated=invalid,
            truncated=torch.zeros(4, dtype=torch.bool, device="cuda"),
            motion=torch.zeros(4, dtype=torch.long, device="cuda"),
            frame=torch.full((4,), step, device="cuda", dtype=torch.long),
            push=torch.zeros(4, 6, device="cuda"),
            push_countdown=torch.full((4,), 200 - step, device="cuda", dtype=torch.long),
            recovering=torch.tensor([True, False, True, False], device="cuda"),
            episode_step=torch.full((4,), 148 + step, device="cuda", dtype=torch.long),
            physics_valid=~invalid,
        )
        algorithm._observe_transition(transition)
        replay.append(**transition)
    before = {
        name: [value.detach().clone() for value in getattr(algorithm, name).parameters()]
        for name in ("world", "actor", "critic")
    }
    for _ in range(2):
        metrics = algorithm.fit_world(replay, bank)
        metrics.update(algorithm.improve_policy(replay, bank))
        assert all(math.isfinite(value) for value in metrics.values())
    for name, values in before.items():
        assert any(not torch.equal(old, new) for old, new in zip(values, getattr(algorithm, name).parameters()))
    assert algorithm.world.input_norm.count.item() == 79
    torch.cuda.synchronize()
