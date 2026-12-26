"""Record the overlap of historical and revised partitions without identifiers."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def audit(run: Path, historical: Path):
    with (run / "frames.csv").open(newline="") as stream:
        frames = {Path(row["image"]).stem: row for row in csv.DictReader(stream)}
    report = {}
    for split in ("train", "val", "test"):
        stems = {Path(line.strip()).stem for line in (historical / f"{split}.txt").read_text().splitlines()
                 if line.strip()}
        test = [frames[stem] for stem in stems if stem in frames and frames[stem]["split"] == "test"]
        report[split] = {
            "historical_frames": len(stems),
            "revised_assignments": dict(Counter(frames[stem]["split"] if stem in frames else "unmatched"
                                                for stem in stems)),
            "revised_test_patients": len({frame["patient"] for frame in test}),
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--historical", type=Path,
                        default=Path(__import__("os").environ.get("JMLMC_DATA_ROOT", "data")) / "data_622_2")
    args = parser.parse_args()
    result = audit(args.run, args.historical)
    (args.run / "historical_partition_overlap.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
