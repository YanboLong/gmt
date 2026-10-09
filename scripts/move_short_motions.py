"""递归遍历文件夹，将运动时长小于指定阈值的 npz 文件移动到另一文件夹，保留路径结构。

参考 replay_npz.py 的 npz 读取方式：joint_pos.shape[0] 为帧数，fps 为帧率，时长 = 帧数/fps。

.. code-block:: bash

    # 用法
    python move_short_motions.py --src_dir /path/to/motions --dst_dir /path/to/short_motions --max_duration 5.0
"""

import argparse
import shutil
from pathlib import Path

import numpy as np


def get_motion_duration(npz_path: Path) -> float | None:
    """从 npz 文件读取运动时长（秒），格式异常时返回 None。"""
    try:
        data = np.load(npz_path, allow_pickle=True)
        if "joint_pos" not in data or "fps" not in data:
            return None
        num_frames = data["joint_pos"].shape[0]
        fps = float(np.asarray(data["fps"]).reshape(-1)[0])
        if fps <= 0:
            return None
        return num_frames / fps
    except Exception:
        return None


def main():
    parser = argparse.ArgumentParser(
        description="将时长小于阈值的 npz 文件移动到目标目录，保留原路径结构。"
    )
    parser.add_argument("--src_dir", type=Path, required=True, help="源文件夹（递归遍历）")
    parser.add_argument("--dst_dir", type=Path, required=True, help="目标文件夹")
    parser.add_argument(
        "--max_duration",
        type=float,
        default=5.0,
        help="时长阈值（秒），小于该值的文件会被移动，默认 5.0",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="仅打印将要移动的文件，不实际移动",
    )
    args = parser.parse_args()

    src_dir = args.src_dir.resolve()
    dst_dir = args.dst_dir.resolve()

    if not src_dir.is_dir():
        raise SystemExit(f"源目录不存在: {src_dir}")

    npz_files = sorted(src_dir.rglob("*.npz"))
    moved_count = 0
    skipped_count = 0
    error_count = 0

    for npz_path in npz_files:
        rel_path = npz_path.relative_to(src_dir)
        duration = get_motion_duration(npz_path)

        if duration is None:
            print(f"[SKIP] 无法解析时长: {npz_path}")
            error_count += 1
            continue

        if duration >= args.max_duration:
            skipped_count += 1
            continue

        dst_path = dst_dir / rel_path

        if args.dry_run:
            print(f"[DRY] {npz_path} -> {dst_path} (duration={duration:.2f}s)")
            moved_count += 1
            continue

        dst_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(npz_path), str(dst_path))
        print(f"[MOVE] {rel_path} (duration={duration:.2f}s)")
        moved_count += 1

    print(
        f"\n完成: 移动 {moved_count} 个, 跳过(>=阈值) {skipped_count} 个, 解析失败 {error_count} 个"
    )


if __name__ == "__main__":
    main()
