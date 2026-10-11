"""Summarize synchronized rollout/PPO timings from a completed training run."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def summarize(directory, warmup=5):
    directory = Path(directory)
    with (directory / 'iteration_timings.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError('No completed iterations')
    def stats(items):
        result = {}
        for key in ('collection_s', 'learning_s', 'compute_s', 'wall_s'):
            values = np.array([float(row[key]) for row in items])
            if not np.isfinite(values).all():
                raise ValueError(f'Non-finite timing: {key}')
            result[key] = dict(mean=float(values.mean()), median=float(np.median(values)),
                               p95=float(np.percentile(values, 95)), min=float(values.min()), max=float(values.max()))
        return result
    result = dict(iterations=len(rows), num_envs=int(rows[0]['num_envs']),
                  steps_per_env=int(rows[0]['steps_per_env']), all_iterations=stats(rows), excluded_warmup=warmup)
    if len(rows) > warmup:
        result['steady_state'] = stats(rows[warmup:])
    for name in ('startup_timing', 'training_completion'):
        path = directory / f'{name}.json'
        if path.exists():
            result[name] = json.loads(path.read_text())
    (directory / 'timing_summary.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_directory')
    parser.add_argument('--warmup', type=int, default=5)
    args = parser.parse_args()
    print(json.dumps(summarize(args.run_directory, args.warmup), indent=2))
