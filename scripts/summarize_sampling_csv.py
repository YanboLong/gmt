"""按文件夹汇总一份采样 CSV：时长、目标份额、已采份额、成功率、误差、采样分数。"""

import argparse
import csv
import math
import unicodedata
from collections import defaultdict
from pathlib import Path


def _num(text: str) -> float | None:
    if text is None or text == "":
        return None
    return float(text)


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2


def _fmt(value: float | None, digits: int) -> str:
    if value is None or not math.isfinite(value):
        return "—"
    return f"{value:.{digits}f}"


def _display_width(text: str) -> int:
    """中文和全角符号占两列，其余占一列。"""
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in text)


def _align_table(rows: list[list[str]], right: set[int]) -> str:
    widths = [max(_display_width(row[col]) for row in rows) for col in range(len(rows[0]))]
    lines = []
    for row in rows:
        cells = []
        for col, text in enumerate(row):
            gap = " " * (widths[col] - _display_width(text))
            cells.append(gap + text if col in right else text + gap)
        lines.append("  ".join(cells))
    return "\n".join(lines)


def _preview_targets(rows: list[dict[str, str]], args: argparse.Namespace) -> list[float]:
    """用 CSV 里的误差和成功率按难度公式重算目标份额，和 commands.py 的 _clip_sampling_terms 一致。"""
    duration = [float(r["duration_s"]) for r in rows]
    difficulty = []
    for r in rows:
        err = _num(r.get("tracking_error_m", ""))
        success = _num(r.get("success_rate", "")) or 0.0
        if err is None:
            difficulty.append(None)
        else:
            difficulty.append(min(err, args.error_clip) + args.fail_weight * (1.0 - success))
    observed = [d for d in difficulty if d is not None]
    reference = _median(observed) or 1.0
    adaptive = []
    for dur, d in zip(duration, difficulty):
        mult = 1.0 if d is None else min(max((d / reference) ** args.power, args.min_mult), args.max_mult)
        adaptive.append(dur * mult)
    total_dur = sum(duration)
    total_adaptive = sum(adaptive)
    return [
        (1.0 - args.floor) * a / total_adaptive + args.floor * dur / total_dur for a, dur in zip(adaptive, duration)
    ]


def summarize(path: Path, args: argparse.Namespace) -> str:
    groups: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or "file" not in reader.fieldnames:
            raise ValueError(f"{path} 不是采样 CSV：缺少 file 列")
        # 新 CSV 用 difficulty，旧的用 tracking_score_m；两者都是「越大越该多采」的分数。
        score_key = "difficulty" if "difficulty" in reader.fieldnames else "tracking_score_m"
        rows_raw = list(reader)
    preview = _preview_targets(rows_raw, args) if args.preview else None
    for idx, row in enumerate(rows_raw):
        folder = Path(row["file"]).parent.name or "(root)"
        bucket = groups[folder]
        for key in ("duration_s", "assigned_share", "success_rate", "tracking_error_m"):
            value = _num(row.get(key, ""))
            if value is not None:
                bucket[key].append(value)
        target = preview[idx] if preview is not None else _num(row.get("target_prob", ""))
        if target is not None:
            bucket["target_prob"].append(target)
        value = _num(row.get(score_key, ""))
        if value is not None:
            bucket["tracking_score_m"].append(value)

    if not groups:
        raise ValueError(f"{path} 没有 clip 行")

    total_duration = sum(sum(bucket["duration_s"]) for bucket in groups.values())
    rows = []
    all_success: list[float] = []
    all_error: list[float] = []
    all_score: list[float] = []
    for folder, bucket in groups.items():
        duration = sum(bucket["duration_s"])
        all_success.extend(bucket["success_rate"])
        all_error.extend(bucket["tracking_error_m"])
        all_score.extend(bucket["tracking_score_m"])
        rows.append(
            (
                sum(bucket["assigned_share"]),
                folder,
                duration,
                duration / total_duration if total_duration else 0.0,
                sum(bucket["target_prob"]),
                sum(bucket["assigned_share"]),
                _mean(bucket["success_rate"]),
                _mean(bucket["tracking_error_m"]),
                _mean(bucket["tracking_score_m"]),
            )
        )
    rows.sort(key=lambda item: item[0], reverse=True)

    table = [["文件夹", "时长", "目标份额", "每秒倍数", "已采份额", "成功率", "平均误差", "采样分数"]]
    for _, folder, duration, duration_share, target, share, success, error, score in rows:
        table.append(
            [
                folder,
                f"{duration / 3600:.2f} h（{duration_share:.1%}）",
                f"{target:.1%}",
                f"{target / duration_share:.2f}x" if duration_share else "—",
                f"{share:.1%}",
                _fmt(success, 2),
                f"{_fmt(error, 3)} m" if error is not None else "—",
                _fmt(score, 2),
            ]
        )
    table.append(
        [
            "全体",
            f"{total_duration / 3600:.1f} h",
            "—",
            "—",
            "—",
            _fmt(_mean(all_success), 2),
            f"{_fmt(_mean(all_error), 3)} m" if all_error else "—",
            f"中位 {_fmt(_median(all_score), 2)}" if all_score else "—",
        ]
    )
    return _align_table(table, right={1, 2, 3, 4, 5, 6, 7})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="sampling_stats 下的 step_*.csv 或 latest.csv")
    parser.add_argument(
        "--preview",
        action="store_true",
        help="不用 CSV 里的 target_prob，而是按难度公式（时长 × (难度/中位数)^power）用误差和成功率重算目标份额",
    )
    parser.add_argument("--power", type=float, default=2.0, help="difficulty_power")
    parser.add_argument("--fail-weight", type=float, default=0.1, help="difficulty_fail_weight")
    parser.add_argument("--min-mult", type=float, default=0.25, help="difficulty_min_mult")
    parser.add_argument("--max-mult", type=float, default=4.0, help="difficulty_max_mult")
    parser.add_argument("--floor", type=float, default=0.02, help="sampling_uniform_floor")
    parser.add_argument("--error-clip", type=float, default=1.0, help="tracking_error_clip")
    args = parser.parse_args()
    print(summarize(args.csv, args))


if __name__ == "__main__":
    main()
