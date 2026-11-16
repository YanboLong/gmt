"""Select an immutable, dataset-balanced monitoring set from an existing index."""

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source/whole_body_tracking"))
from whole_body_tracking.utils.motion_catalog import catalogue_digest, load_catalogue, write_catalogue


def select_fixed_catalogue(catalogue, per_dataset=32, seed=20261113):
    if per_dataset <= 0:
        raise ValueError("per_dataset must be positive")
    selected = []
    for dataset in range(len(catalogue["datasets"])):
        candidates = sorted((m for m in catalogue["motions"] if m["dataset"] == dataset), key=lambda m: m["path"])
        random.Random(f"{seed}:{dataset}").shuffle(candidates)
        selected.extend(sorted(candidates[:per_dataset], key=lambda m: m["path"]))
    return dict(catalogue, motions=selected, monitoring_set={
        "source_digest": catalogue_digest(catalogue), "seed": seed, "per_dataset": per_dataset,
        "held_out": False,  # These clips are NOT removed from the training catalogue.
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("--output", required=True)
    parser.add_argument("--per-dataset", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20261113)
    args = parser.parse_args()
    catalogue = select_fixed_catalogue(load_catalogue(args.source), args.per_dataset, args.seed)
    output = Path(args.output)
    if output.exists() and catalogue_digest(load_catalogue(output)) != catalogue_digest(catalogue):
        raise SystemExit("Existing evaluation set differs; choose a new output path to preserve comparisons")
    write_catalogue(catalogue, output)
    print(f"Fixed monitoring set: {len(catalogue['motions'])} clips, {catalogue_digest(catalogue)} -> {output}")


if __name__ == "__main__":
    main()
