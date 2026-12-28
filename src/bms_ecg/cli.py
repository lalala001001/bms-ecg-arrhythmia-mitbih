"""Command line interface:  python -m bms_ecg <command> [options]"""
from __future__ import annotations

import argparse
from typing import List, Optional

from . import pipeline
from .preprocessing import MODES


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m bms_ecg",
        description="MIT-BIH ECG arrhythmia pipeline: acquisition, exploration, preprocessing, "
                    "Pan-Tompkins QRS detection, beat features, inter-patient classification.")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("download", help="download the MIT-BIH Arrhythmia Database (PhysioNet, ~90 MB)")
    sub.add_parser("explore", help="dataset statistics: records, annotation symbols, AAMI classes")
    p = sub.add_parser("process", help="detection + matching + feature extraction for a split")
    p.add_argument("--split", default="DS1", choices=["DS1", "DS2", "both"])
    p.add_argument("--mode", default="standard", choices=list(MODES))
    p = sub.add_parser("train", help="train and evaluate the model zoo (DS1 -> DS2)")
    p.add_argument("--no-cv", action="store_true", help="skip the record-wise cross-validation")
    p.add_argument("--seed", type=int, default=42)
    p = sub.add_parser("ablation", help="filter ablation: 0.5-40 Hz vs 0.5-4 Hz feature extraction")
    p.add_argument("--seed", type=int, default=42)
    sub.add_parser("figures", help="regenerate the report figures")
    p = sub.add_parser("all", help="run the complete pipeline end to end")
    p.add_argument("--no-cv", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: Optional[List[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "download":
        pipeline.download_mitdb()
    elif args.command == "explore":
        pipeline.explore()
    elif args.command == "process":
        splits = ["DS1", "DS2"] if args.split == "both" else [args.split]
        for split in splits:
            pipeline.process_split(split, mode=args.mode)
    elif args.command == "train":
        pipeline.train(use_cv=not args.no_cv, seed=args.seed)
    elif args.command == "ablation":
        pipeline.ablation(seed=args.seed)
    elif args.command == "figures":
        pipeline.figures()
    elif args.command == "all":
        pipeline.run_all(use_cv=not args.no_cv, seed=args.seed)
    else:  # pragma: no cover
        raise SystemExit(f"unknown command {args.command}")


if __name__ == "__main__":
    main()
