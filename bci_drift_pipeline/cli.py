"""Command-line interface for the reusable BCI drift pipeline."""

from __future__ import annotations

import argparse
from typing import Iterable

from .datasets import get_spec, list_datasets
from .runner import DEFAULT_METHODS, run_experiment


def parse_subjects(text: str) -> list[int] | None:
    if text.lower() == "all":
        return None
    subjects = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            subjects.extend(range(int(a), int(b) + 1))
        else:
            subjects.append(int(part))
    return sorted(set(subjects))


def parse_fracs(text: str) -> tuple[float, ...]:
    return tuple(float(x.strip()) for x in text.split(",") if x.strip())


def main(argv: Iterable[str] | None = None):
    parser = argparse.ArgumentParser(
        prog="python -m bci_drift_pipeline",
        description=(
            "Cross-session BCI drift evaluation: CSP baseline, Euclidean "
            "alignment (EA), Riemannian alignment + tangent space (RA-TS), "
            "CORAL, and optional target-session calibration."
        ),
    )
    parser.add_argument("--list-datasets", action="store_true",
                        help="list supported datasets and exit")
    parser.add_argument("--dataset", default="BNCI2014_001",
                        help="dataset name (default: BNCI2014_001)")
    parser.add_argument("--subjects", default="all",
                        help="e.g. 'all', '1-9', '1,3,5' (default: all)")
    parser.add_argument(
        "--methods",
        default=",".join(DEFAULT_METHODS),
        help="comma-separated methods: baseline,ea,ra_ts,coral,csp_cal,ra_ts_cal",
    )
    parser.add_argument("--cal-fracs", default="0.10",
                        help="comma-separated target-session label fractions")
    parser.add_argument("--pair-limit", type=int, default=None,
                        help="optional limit on ordered session pairs per subject")
    parser.add_argument("--output-dir", default="bci_drift_runs",
                        help="root output directory")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.list_datasets:
        for name in list_datasets():
            spec = get_spec(name)
            print(f"{name:16s} chance={spec.chance:.0%}  {spec.description}")
        return

    spec = get_spec(args.dataset)
    dataset = spec.build()
    subjects = parse_subjects(args.subjects)
    if subjects is None:
        subjects = list(dataset.subject_list)
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    fracs = parse_fracs(args.cal_fracs)

    print(
        f"Dataset={spec.name} subjects={subjects} methods={methods} "
        f"cal_fracs={fracs} pair_limit={args.pair_limit}",
        flush=True,
    )
    df, summary, out_dir = run_experiment(
        dataset_name=spec.name,
        subjects=subjects,
        methods=methods,
        cal_fracs=fracs,
        pair_limit=args.pair_limit,
        output_dir=args.output_dir,
    )
    print("\nDone.")
    print(f"  results: {out_dir / 'results.csv'}")
    print(f"  summary: {out_dir / 'summary.json'}")
    print(f"  plot:    {out_dir / 'methods.png'}")
    print(f"  n_subjects={summary['n_subjects']} chance={summary['chance']:.0%}")
    for name, info in summary["conditions"].items():
        if isinstance(info, dict) and "mean" in info and not name.startswith("baseline_vs_"):
            print(f"  {name:24s} {info['mean']:.4f} ± {info['sd']:.4f}")


if __name__ == "__main__":
    main()
