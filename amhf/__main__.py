"""Command-line entry point for the synthetic AMHF R32F pipeline."""

import argparse
from pathlib import Path

from .pipeline import run


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run AMHF R32F on synthetic survey data.")
    parser.add_argument("--out", required=True, type=Path, help="new or empty output directory")
    parser.add_argument("--config", type=Path, help="JSON overrides for the synthetic example")
    parser.add_argument("--development", type=Path, help="synthetic development samples with targets")
    parser.add_argument("--test-history", type=Path, help="synthetic test histories, without targets")
    parser.add_argument("--test-truth", type=Path, help="separate synthetic test targets for scoring")
    args = parser.parse_args(argv)

    import torch

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    try:
        summary = run(
            args.out, config=args.config, development=args.development,
            test_history=args.test_history, test_truth=args.test_truth,
        )
    except (ValueError, OSError) as exc:
        parser.exit(2, f"amhf: {exc}\n")
    print(
        f"Synthetic R32F: {len(summary['test_ids'])} test cases, "
        f"{summary['station_count']} stations, {len(summary['horizons_years'])} horizons."
    )


if __name__ == "__main__":
    main()
