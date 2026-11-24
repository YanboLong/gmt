"""SwanLab scalar adapter: one batch per PPO update, no TensorBoard writer.

Only the runner's global rank zero creates this adapter. Logging is auxiliary:
SDK errors drop the current batch, warn and back off instead of stopping PPO.
"""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
import time

from whole_body_tracking.utils.storage_safety import is_storage_full, storage_guard


def _config(value):
    """Convert Isaac configs to SDK-safe data without serializing credentials."""
    if hasattr(value, 'to_dict'):
        value = value.to_dict()
    if isinstance(value, dict):
        return {str(k): _config(v) for k, v in value.items()
                if not any(s in str(k).lower() for s in ('api_key', 'password', 'token', 'secret'))}
    if isinstance(value, (list, tuple)):
        return [_config(v) for v in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


class SwanLabSummaryWriter:
    def __init__(self, log_dir, flush_secs=10, cfg=None):
        # Fail clearly for a missing optional dependency, before any SDK work.
        try:
            import swanlab
        except ImportError as error:
            raise ImportError('SwanLab logger requires: python -m pip install "swanlab==0.10.6"') from error
        self.sdk = swanlab
        cfg = cfg or {}
        self.log_dir = Path(log_dir)
        self.guard = storage_guard(log_dir)
        self.project = cfg.get('swanlab_project', 'gmt')
        self.workspace = cfg.get('swanlab_workspace')
        self.mode = cfg.get('swanlab_mode') or os.environ.get('SWANLAB_MODE', 'online')
        if self.mode not in {'online', 'offline', 'disabled'}:
            raise ValueError('swanlab_mode must be online, offline or disabled')
        # Mount aliases /mnt/workspace and /cpfs01/user/S0 must share an ID.
        identity = f'{self.workspace or ""}/{self.project}/{self.log_dir.parent.name}/{self.log_dir.name}'
        self.run_id = cfg.get('swanlab_run_id') or hashlib.sha256(identity.encode()).hexdigest()[:21]
        self.sdk_logdir = cfg.get('swanlab_logdir') or os.environ.get('SWANLAB_LOGDIR') or str(self.log_dir / 'swanlab')
        self.run = None
        self.config = {}
        self.batch = {}
        self.step = None
        self.retry_at = 0.0
        self.warn_at = 0.0

    def log_config(self, env_cfg, runner_cfg, alg_cfg, policy_cfg):
        self.config = _config(dict(env_cfg=env_cfg, runner_cfg=runner_cfg,
                                   alg_cfg=alg_cfg, policy_cfg=policy_cfg))

    def add_scalar(self, tag, scalar_value, global_step=None, **kwargs):
        if global_step is None or int(global_step) != global_step or global_step < 0:
            raise ValueError('SwanLab scalar step must be a nonnegative PPO iteration')
        if self.step is not None and self.step != int(global_step):
            self.flush()
        self.step = int(global_step)
        value = float(scalar_value)
        if math.isfinite(value):
            self.batch[tag] = value

    def _failed(self, error):
        if is_storage_full(error):
            self.guard.fail('SwanLab', error)
        now = time.monotonic()
        self.retry_at = now + max(1.0, self.guard.retry_seconds)
        if now >= self.warn_at:
            print(f'[SwanLab] logging paused ({type(error).__name__}: {error}); '
                  'training continues; this metric batch is dropped', flush=True)
            self.warn_at = now + 60
        run, self.run = self.run, None
        if run is not None:
            try:
                run.finish()
            except Exception:
                pass  # A broken logging session cannot terminate training.

    def flush(self):
        batch, self.batch = self.batch, {}
        if not batch or time.monotonic() < self.retry_at:
            return
        try:
            if not self.guard.ready():
                return
            if self.run is None:
                self.run = self.sdk.init(
                    project=self.project, workspace=self.workspace,
                    experiment_name=self.log_dir.name, logdir=self.sdk_logdir,
                    mode=self.mode, id=self.run_id, resume='allow', reinit=True,
                    config=self.config, on_online_error='offline',
                    settings={'terminal': {'proxy_type': 'none'},
                              'probe': {'hardware': False, 'runtime': False, 'requirements': False,
                                        'git': False, 'monitor': False}},
                )
            self.run.log(batch, step=self.step)
        except Exception as error:
            self._failed(error)

    def close(self):
        self.flush()
        run, self.run = self.run, None
        if run is not None:
            try:
                run.finish()
            except Exception as error:
                self._failed(error)
