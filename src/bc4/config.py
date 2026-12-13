"""Single source of truth for policy parameters, paths, seeds and orderings.

Every other module imports from here; no policy number, path or sector name
is hard-coded anywhere else in the project.

Units
-----
All monetary amounts are in EUR internally. Rates (PD, LGD, operating cost,
hurdle) are decimal fractions per year (``0.0035`` = 0.35 %). Spreads in the
raw data are in basis points (``spread_bps``; 100 bps = 1 %).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final

# ---------------------------------------------------------------------------
# Bank policy parameters (Business Case 4, Section 1)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PolicyParameters:
    """Bank policy parameters approved by the Board.

    Attributes
    ----------
    confidence_level : float
        One-year confidence level for VaR / economic capital (decimal).
    operating_cost_rate : float
        Operating cost of running the loans, as a fraction of EAD per year.
    hurdle_rate : float
        Minimum return on capital demanded by shareholders, per year.
    capital_budget_eur : float
        Capital (cushion) budget approved by the Board, in EUR.
    """

    confidence_level: float = 0.999
    operating_cost_rate: float = 0.0035
    hurdle_rate: float = 0.15
    capital_budget_eur: float = 40_000_000.0


POLICY: Final[PolicyParameters] = PolicyParameters()

# ---------------------------------------------------------------------------
# Regulatory constants (Basel Framework, CRE31/CRE32). Not bank policy.
# ---------------------------------------------------------------------------

#: Regulatory PD floor for corporate exposures (5 bp): finalised Basel III,
#: CRE32, and EU CRR3. Applied ONLY in regulatory calculations (Basel IRB
#: formula, Step 3). Expected loss and the Monte Carlo use the bank's own
#: estimated PDs, unfloored (decision 1.6 in docs/decisions.md).
REGULATORY_PD_FLOOR: Final[float] = 0.0005

#: PD floor stated in the case (3 bp; Basel II / CRR2). Used only as a
#: reconciliation line in Step 3 and as the Step 1 data-quality reference.
STATEMENT_PD_FLOOR: Final[float] = 0.0003

#: Confidence level of the IRB risk-weight function (CRE31). Fixed by the
#: regulation, independently of the bank's own policy level (POLICY), even
#: though both are 99.9% here.
REGULATORY_CONFIDENCE_LEVEL: Final[float] = 0.999

#: Bounds on effective maturity M in the IRB formula (CRE32): M_reg = min(max(M, 1), 5).
MATURITY_FLOOR_YEARS: Final[float] = 1.0
MATURITY_CAP_YEARS: Final[float] = 5.0

#: Minimum capital ratio: regulatory capital = 8% x RWA; RWA = 12.5 x K x EAD.
MIN_CAPITAL_RATIO: Final[float] = 0.08
RWA_MULTIPLIER: Final[float] = 12.5

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

#: Master seed for every random number generator in the project.
#: Steps derive their own streams from it (e.g. ``np.random.SeedSequence``).
SEED: Final[int] = 20261212

# ---------------------------------------------------------------------------
# Data schema and orderings
# ---------------------------------------------------------------------------

#: Canonical sector order = the row/column order of ``sector_correlations.csv``.
#: Used for every table, figure and (later) for the factor index of each loan.
SECTOR_ORDER: Final[tuple[str, ...]] = (
    "Energy",
    "Real Estate",
    "Retail",
    "Manufacturing",
    "Transport",
    "Technology",
)

#: Rating grades: 1 = very safe ... 7 = very risky.
RATING_GRADES: Final[tuple[int, ...]] = (1, 2, 3, 4, 5, 6, 7)

#: Grades considered "sub-investment / high risk" for the Step 1 KPI.
HIGH_RISK_GRADES: Final[tuple[int, ...]] = (5, 6, 7)

#: Known collateral types, ordered from strongest to weakest protection.
COLLATERAL_TYPES: Final[tuple[str, ...]] = ("Real estate", "Receivables", "Unsecured")

#: Expected columns of ``portfolio_data.csv`` and the dtype used to read them.
#: Numerics are read as float64 first so that missing values can be detected
#: and reported by the validator rather than crashing the parser; integer
#: columns are cast after validation (see :mod:`bc4.data`).
PORTFOLIO_COLUMNS: Final[dict[str, str]] = {
    "loan_id": "string",
    "sector": "string",
    "rating_grade": "float64",
    "ead": "float64",
    "collateral": "string",
    "lgd": "float64",
    "maturity": "float64",
    "pd": "float64",
    "spread_bps": "float64",
}

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[2]
DATA_RAW_DIR: Final[Path] = PROJECT_ROOT / "data" / "raw"
PORTFOLIO_CSV: Final[Path] = DATA_RAW_DIR / "portfolio_data.csv"
CORRELATIONS_CSV: Final[Path] = DATA_RAW_DIR / "sector_correlations.csv"

OUTPUTS_DIR: Final[Path] = PROJECT_ROOT / "outputs"
FIGURES_DIR: Final[Path] = OUTPUTS_DIR / "figures"
TABLES_DIR: Final[Path] = OUTPUTS_DIR / "tables"
#: Simulation results reused across steps and runs (git-ignored; rebuilt from the seed).
CACHE_DIR: Final[Path] = OUTPUTS_DIR / "cache"

#: SHA-256 of the raw files as received. ``data/raw`` must never be modified;
#: :func:`bc4.data.verify_raw_checksums` fails loudly if a file has changed.
RAW_CHECKSUMS: Final[dict[str, str]] = {
    "portfolio_data.csv": "e6333dac8fcfe8dddd5be7ef85cb732924bd3ac005041c9994fa09d33b894147",
    "sector_correlations.csv": "a190e58f8522f0bdc66a371d4a4d0a2e7de4f351fa50f3e5986a16eaf2f20099",
}

# ---------------------------------------------------------------------------
# Display conventions
# ---------------------------------------------------------------------------

EUR_PER_MILLION: Final[float] = 1_000_000.0

#: Threshold defining the "large tickets" (the six loans of EUR 20-38 M found
#: in Step 1). Analysis convention only, not a regulatory large-exposure limit.
LARGE_EXPOSURE_THRESHOLD_EUR: Final[float] = 20_000_000.0
