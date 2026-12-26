"""Usage: python train.py {yolo,revision,matrix,rtdetr,rfdetr} [options].

Run with a model name and --help for dataset and checkpoint arguments.
"""
import argparse
import os
import sys
from pathlib import Path

SCRIPTS = {
    "yolo": "train_yolo.py",
    "revision": "jmlmc_training.py",
    "matrix": "train_matrix.py",
    "rtdetr": "train_rtdetr.py",
    "rfdetr": "train_rfdetr.py",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=SCRIPTS)
    args = parser.parse_args(sys.argv[1:2])
    script = Path(__file__).resolve().parent / "pipe" / SCRIPTS[args.model]
    os.execv(sys.executable, [sys.executable, str(script), *sys.argv[2:]])


if __name__ == "__main__":
    main()
