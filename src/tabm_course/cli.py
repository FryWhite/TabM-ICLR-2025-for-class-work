"""Command line entry points for smoke tests, experiments, matrices, and reports."""

import argparse
from pathlib import Path

from tabm_course.experiment import run_synthetic_smoke_experiment
from tabm_course.reporting import aggregate_results
from tabm_course.training import ExperimentConfig, run_experiment

SEEDS = (42, 52, 62, 72, 82)
K_VALUES = (1, 4, 8, 16)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="TabM course reproduction")
    subparsers = parser.add_subparsers(dest="command", required=True)
    smoke = subparsers.add_parser("smoke")
    smoke.add_argument("--output", type=Path, default=Path("outputs/smoke"))
    train = subparsers.add_parser("train")
    train.add_argument(
        "--dataset", choices=("adult", "covertype", "california_housing"), required=True
    )
    train.add_argument(
        "--model",
        choices=("dummy", "hist_gradient_boosting", "mlp", "tabm"),
        required=True,
    )
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--k", type=int, choices=K_VALUES, default=1)
    train.add_argument("--max-samples", type=int)
    train.add_argument("--max-epochs", type=int, default=50)
    train.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    train.add_argument("--output", type=Path, default=Path("outputs/runs"))
    matrix = subparsers.add_parser("matrix")
    matrix.add_argument("--owner", choices=("a", "b"), required=True)
    matrix.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    matrix.add_argument("--output", type=Path, default=Path("outputs/runs"))
    report = subparsers.add_parser("aggregate")
    report.add_argument("--results", type=Path, default=Path("outputs/runs"))
    report.add_argument("--output", type=Path, default=Path("results"))
    return parser


def main() -> None:
    args = _parser().parse_args()
    if args.command == "smoke":
        print(run_synthetic_smoke_experiment(args.output, seed=42))
    elif args.command == "train":
        config = ExperimentConfig(
            dataset=args.dataset,
            model=args.model,
            seed=args.seed,
            k=args.k,
            max_samples=args.max_samples,
            max_epochs=args.max_epochs,
            device=args.device,
        )
        print(run_experiment(config, args.output))
    elif args.command == "matrix":
        datasets = (
            ("adult", "covertype") if args.owner == "a" else ("california_housing",)
        )
        for dataset in datasets:
            run_experiment(
                ExperimentConfig(dataset=dataset, model="dummy"), args.output
            )
            for model in ("hist_gradient_boosting", "mlp"):
                for seed in SEEDS:
                    run_experiment(
                        ExperimentConfig(
                            dataset=dataset, model=model, seed=seed, device=args.device
                        ),
                        args.output,
                    )
            for k in K_VALUES:
                for seed in SEEDS:
                    run_experiment(
                        ExperimentConfig(
                            dataset=dataset,
                            model="tabm",
                            seed=seed,
                            k=k,
                            device=args.device,
                        ),
                        args.output,
                    )
    else:
        raw, summary = aggregate_results(args.results, args.output)
        print(raw)
        print(summary)


if __name__ == "__main__":
    main()
