"""Run every implemented step of the case end to end and regenerate all outputs.

Usage
-----
    python pipeline.py            # all implemented steps
    python pipeline.py --steps 1  # a subset
    python pipeline.py --force-simulation  # ignore the simulation cache in outputs/cache
"""

from __future__ import annotations

import argparse
import inspect
import logging
import time
from collections.abc import Callable

import matplotlib

matplotlib.use("Agg")  # headless: figures are written to disk only

from bc4 import config  # noqa: E402
from bc4.data import load_data, verify_raw_checksums  # noqa: E402
from bc4.steps import (  # noqa: E402
    step01_portfolio,
    step02_expected_loss,
    step03_regulatory_capital,
    step04_vasicek,
    step05_monte_carlo,
    step06_sectors,
    step07_sensitivity,
    step08_allocation,
    step09_raroc,
    step10_stress_benchmark,
    step11_t_copula,
)

LOG = logging.getLogger("bc4.pipeline")

#: Implemented steps, in execution order.
STEPS: dict[int, Callable[..., object]] = {
    1: step01_portfolio.run,
    2: step02_expected_loss.run,
    3: step03_regulatory_capital.run,
    4: step04_vasicek.run,
    5: step05_monte_carlo.run,
    6: step06_sectors.run,
    7: step07_sensitivity.run,
    8: step08_allocation.run,
    9: step09_raroc.run,
    10: step10_stress_benchmark.run,
    11: step11_t_copula.run,
}


def main(argv: list[str] | None = None) -> None:
    """Parse arguments and run the selected steps."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", type=int, nargs="+", default=sorted(STEPS), help="steps to run (default: all)")
    parser.add_argument("--force-simulation", action="store_true",
                        help="re-simulate even if outputs/cache holds a matching simulation")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-7s %(message)s", datefmt="%H:%M:%S")

    unknown = sorted(set(args.steps) - set(STEPS))
    if unknown:
        parser.error(f"step(s) not implemented yet: {unknown}")

    verify_raw_checksums()
    LOG.info("Raw data checksums OK (%s)", config.DATA_RAW_DIR)
    data = load_data(verify_checksums=False)
    LOG.info("Data loaded and validated: %d loans, %d sectors", data.n_loans, len(data.correlations))

    for step in sorted(args.steps):
        t0 = time.perf_counter()
        run = STEPS[step]
        extra = {"force_simulation": args.force_simulation} if "force_simulation" in inspect.signature(run).parameters else {}
        run(data=data, save=True, close_figures=True, **extra)
        LOG.info("Step %d done in %.1f s", step, time.perf_counter() - t0)
    LOG.info("Outputs in %s", config.OUTPUTS_DIR)


if __name__ == "__main__":
    main()
