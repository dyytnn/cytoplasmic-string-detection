"""
train_matrix.py — Phase 0.3 multi-seed training harness.

Wraps the exact hyperparameters used by pipe/train_baseline_{obb_gpu0,hbb_gpu1}.py
so every Phase 1/2 arm is a controlled variation of ONE baseline config,
never a from-scratch hyperparameter choice. Only fields explicitly listed
in an arm's `overrides` differ from the baseline.

Run naming convention :
    runs/p{phase}/{arm}__s{seed}

Usage
-----
Single arm:
    python train_matrix.py --task obb --arm obb_base --seed 1 --phase 1 --device cuda:0

From a YAML list (one arm per entry) -- see pipe/matrix_configs/*.yaml:
    python train.py matrix --config pipe/matrix_configs/phase1_baseline_seeds.yaml --device cuda:0

Smoke test (no real training, 2 epochs, does not touch GPU queue state):
    python train_matrix.py --task detect --arm smoke --seed 0 --phase 0 --device cuda:0 --epochs 2
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "pipe"))

DATA_ROOT = Path(os.getenv("CS_DATA_ROOT", REPO / "data")).resolve()
DATA_OBB = DATA_ROOT / "obb" / "data.yaml"
DATA_HBB = DATA_ROOT / "hbb" / "data.yaml"
DATA_SEG = DATA_ROOT / "pose" / "data.yaml"

# ---------------------------------------------------------------------------
# Baseline hyperparameters -- MUST match pipe/train_baseline_{obb,hbb}_gpu*.py
# exactly (Phase 1 principle: only the tested variable changes).
# ---------------------------------------------------------------------------

_BASELINE_COMMON = dict(
    epochs=250,
    imgsz=800,
    batch=8,
    workers=4,
    mosaic=0.0,
    close_mosaic=50,
    flipud=0.0,
    fliplr=0.5,
    degrees=10.0,
    scale=0.3,
    shear=2.0,
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    auto_augment="randaugment",
    erasing=0.4,
    optimizer="AdamW",
    lr0=0.001,
    lrf=0.01,
    weight_decay=5e-4,
    warmup_epochs=3.0,
    patience=50,
    save=True,
    plots=True,
    deterministic=True,
)

TASK_DEFAULTS = {
    "obb": dict(
        base_model="yolo11m-obb.pt",
        data=str(DATA_OBB),
        task="obb",
        trainer_name="OBBTrainerWithCropAndRotate",
    ),
    "detect": dict(
        base_model="yolo11m.pt",
        data=str(DATA_HBB),
        task="detect",
        trainer_name="HBBTrainerWithCrop",
    ),
    "pose": dict(
        # Phase 2 / Idea 4 . Segment
        # representation: box + 2 endpoints. Augmentation profile matches
        # hbb_base (crop-only via PoseDatasetWithCrop, no extra rotate) --
        # see pipe/pose_augment.py.
        base_model="yolo11m-pose.pt",
        data=str(DATA_SEG),
        task="pose",
        trainer_name="PoseTrainerWithCrop",
    ),
    "detect_aux": dict(
        # Phase 1.3 / I-C . Same base
        # model + data as plain "detect" -- only the trainer differs
        # (HBBAuxTrainer: DetectAux head + AuxAngleLoss + theta-carrying
        # dataset). NOT the OBB-derived init (I-A is a separate axis).
        base_model="yolo11m.pt",
        data=str(DATA_HBB),
        task="detect",
        trainer_name="HBBAuxTrainer",
    ),
}

_TRAINER_MODULES = {
    "HBBAuxTrainer": "aux_angle.trainer",
    "PoseTrainerWithCrop": "pose_augment",
}


def _resolve_trainer(trainer_name: str):
    module_name = _TRAINER_MODULES.get(trainer_name, "obb_augment")
    import importlib
    mod = importlib.import_module(module_name)
    trainer = getattr(mod, trainer_name)
    if trainer is None:
        raise RuntimeError(
            f"{trainer_name} is None in {module_name} (likely an import guard fallback) -- "
            "check that module's try/except around the trainer class definition."
        )
    return trainer


def build_run_name(phase: int, arm: str, seed: int) -> str:
    return f"p{phase}/{arm}__s{seed}"


def train_one_arm(task: str, arm: str, seed: int, phase: int, device: str,
                   overrides: dict | None = None, base_weights: str | None = None,
                   dry_run: bool = False, auto_resume: bool = True):
    """Train one configuration, resuming from an existing checkpoint by default."""


    run_name = build_run_name(phase, arm, seed)
    project = str(REPO / "runs")
    name_parts = run_name.split("/")
    project = str(Path(project) / name_parts[0])
    name = name_parts[1]

    last_pt = Path(project) / name / "weights" / "last.pt"
    best_pt = Path(project) / name / "weights" / "best.pt"

    if auto_resume and not dry_run:
        # Fall back to the best checkpoint if the most recent one is unreadable.
        for ckpt_path in (last_pt, best_pt):
            if not ckpt_path.exists():
                continue
            try:
                print(f"=== train_matrix: {run_name} (RESUMING from {ckpt_path.name}) ===")
                from ultralytics import YOLO
                model = YOLO(str(ckpt_path))
                model.train(resume=True)
                return {"run_name": run_name, "project": project, "name": name, "resumed": True}
            except AssertionError as e:
                if "nothing to resume" in str(e):
                    print(f"=== train_matrix: {run_name} -- ALREADY COMPLETE ({e}); skipping ===")
                    return {"run_name": run_name, "project": project, "name": name, "already_complete": True}
                print(f"[WARN] {run_name}: resume from {ckpt_path.name} failed (AssertionError: {e}); "
                      f"trying next fallback")
            except Exception as e:
                print(f"[WARN] {run_name}: resume from {ckpt_path.name} failed "
                      f"({type(e).__name__}: {e}); trying next fallback")
        print(f"=== train_matrix: {run_name} -- no usable checkpoint to resume from, starting FRESH ===")

    defaults = dict(TASK_DEFAULTS[task])
    cfg = dict(_BASELINE_COMMON)
    cfg.update({k: v for k, v in defaults.items() if k not in ("base_model", "trainer_name")})
    if overrides:
        cfg.update(overrides)

    cfg["seed"] = seed
    cfg["device"] = device
    cfg["project"] = project
    cfg["name"] = name
    cfg["data"] = cfg.get("data", defaults["data"])

    weights = base_weights or defaults["base_model"]


    # Pass the auxiliary loss weight outside the Ultralytics argument schema.
    ang_weight = cfg.pop("ang_weight", None)

    print(f"=== train_matrix: {run_name} ===")
    print(f"  task={task}  weights={weights}  device={device}")
    print(f"  overrides={overrides}")
    for k, v in sorted(cfg.items()):
        print(f"    {k} = {v}")

    if dry_run:
        print("[dry-run] not launching training.")
        return {"run_name": run_name, "project": project, "name": name, "cfg": cfg}

    if ang_weight is not None:
        os.environ["AUX_ANG_WEIGHT"] = str(ang_weight)
        print(f"  AUX_ANG_WEIGHT (env) = {ang_weight}")

    from ultralytics import YOLO
    trainer_cls = _resolve_trainer(defaults["trainer_name"])
    model = YOLO(weights)
    model.train(trainer=trainer_cls, **cfg)
    return {"run_name": run_name, "project": project, "name": name, "cfg": cfg}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", help="YAML file with a list of arms (see pipe/matrix_configs/)")
    ap.add_argument("--task", choices=sorted(TASK_DEFAULTS))
    ap.add_argument("--arm", help="arm name, e.g. hbb_deg180")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--phase", type=int)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--epochs", type=int, help="override epochs (e.g. for a smoke test)")
    ap.add_argument("--dry-run", action="store_true", help="print config, do not train")
    ap.add_argument("--no-auto-resume", action="store_true",
                    help="force fresh restart even if a last.pt from an interrupted attempt exists "
                         "(default: auto-resume from last.pt when present)")
    args = ap.parse_args()

    jobs = []
    if args.config:
        with open(args.config) as f:
            jobs = yaml.safe_load(f)["arms"]
    else:
        assert args.task and args.arm and args.seed is not None and args.phase is not None, \
            "single-arm mode requires --task --arm --seed --phase"
        overrides = {}
        if args.epochs:
            overrides["epochs"] = args.epochs
        jobs = [{"task": args.task, "arm": args.arm, "seed": args.seed, "phase": args.phase,
                 "overrides": overrides}]

    failures = []
    for job in jobs:
        run_name = build_run_name(job["phase"], job["arm"], job["seed"])
        try:
            train_one_arm(
                task=job["task"], arm=job["arm"], seed=job["seed"], phase=job["phase"],
                device=args.device, overrides=job.get("overrides"),
                base_weights=job.get("base_weights"), dry_run=args.dry_run,
                auto_resume=not args.no_auto_resume,
            )
        except Exception as e:
            failures.append(run_name)
            print(f"[ERROR] arm '{run_name}' raised {type(e).__name__}: {e} -- SKIPPING, continuing with next arm")
    if failures:
        raise SystemExit("Failed runs: " + ", ".join(failures))


if __name__ == "__main__":
    main()
