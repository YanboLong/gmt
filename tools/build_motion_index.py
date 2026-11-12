"""Build an S0-style metadata index for Sonic v1 without launching simulation."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source/whole_body_tracking"))

from whole_body_tracking.utils.motion_catalog import build_catalogue, catalogue_digest, write_catalogue


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="GMT NPZ, directory, or motion dataset YAML")
    parser.add_argument("--output", required=True, help="JSON index; all DLC workers use this as --motion_file")
    parser.add_argument("--data-root", help="Common data directory, defaults to the common parent of all motions")
    args = parser.parse_args()
    catalogue = build_catalogue(args.source, data_root=args.data_root)
    write_catalogue(catalogue, args.output)
    print(f"Indexed {len(catalogue['motions'])} motions: {Path(args.output).resolve()}")
    print(f"Catalogue SHA256: {catalogue_digest(catalogue)}")


if __name__ == "__main__":
    main()
