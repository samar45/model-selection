"""
main.py
=======
Entry point for the Time Series Model Recommender.

Usage
-----
# Run demo on all built-in scenarios:
python main.py --demo

# Run on your own CSV:
python main.py --file data.csv --target sales --top 3

# Run on CSV with explicit options:
python main.py --file data.csv --target sales --datetime date --freq M

# Save JSON report:
python main.py --file data.csv --target sales --json report.json

# Run test suite:
python main.py --test
"""

import sys
import os
import argparse
import logging

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(__file__))

from config import LOG_LEVEL
from recommender import Recommender
from formatter import save_json


# ─────────────────────────────────────────────────────────────────────────────
def setup_logging(verbose: bool = False):
    level = logging.DEBUG if verbose else getattr(logging, LOG_LEVEL)
    logging.basicConfig(
        level  = level,
        format = "%(levelname)s │ %(name)s │ %(message)s",
    )


# ─────────────────────────────────────────────────────────────────────────────
def run_demo():
    """Run recommender on all 8 built-in synthetic scenarios."""
    from generate_samples import (
        gen_monthly_seasonal, gen_daily_trending, gen_financial_garch,
        gen_multivariate_exog, gen_nonlinear_large, gen_intermittent_demand,
        gen_short_simple, gen_multi_seasonal,
    )

    scenarios = [
        ("Monthly Seasonal Sales",     gen_monthly_seasonal,    "sales",    None),
        ("Daily Trending Temperature", gen_daily_trending,      "temperature", None),
        ("Financial Returns (GARCH)",  gen_financial_garch,     "returns",  None),
        ("Multivariate + Exogenous",   gen_multivariate_exog,   "demand",   None),
        ("Non-linear Large Dataset",   gen_nonlinear_large,     "value",    None),
        ("Intermittent Demand",        gen_intermittent_demand, "units",    None),
        ("Short Linear Revenue",       gen_short_simple,        "revenue",  None),
        ("Multi-seasonal Traffic",     gen_multi_seasonal,      "traffic",  None),
    ]

    rec = Recommender(top_n=3)
    for title, gen_fn, target, freq in scenarios:
        print(f"\n{'▶' * 3}  SCENARIO: {title}")
        path   = gen_fn()
        result = rec.recommend(path, target_col=target, frequency=freq)
        result.print_report(top_n=3)


# ─────────────────────────────────────────────────────────────────────────────
def run_file(args):
    """Run recommender on a user-supplied file."""
    rec    = Recommender(top_n=args.top)
    result = rec.recommend(
        source       = args.file,
        target_col   = args.target if args.target else None,
        datetime_col = args.datetime if args.datetime else None,
        exog_cols    = args.exog.split(",") if args.exog else None,
        frequency    = args.freq if args.freq else None,
    )
    result.print_report(top_n=args.top)

   ## to show all raw test results, uncomment the following block. Note that this can be very verbose for large datasets. 
    if args.show_tests:
        print("\nRAW STATISTICAL TEST RESULTS\n")
        for name, test in result.fingerprint["raw_tests"].items():
            print(f"{name.upper()}")
            for k, v in test.items():
                print(f"   {k}: {v}")
            print()

    if args.json:
        save_json(result, args.json)
        print(f"\n  JSON report saved → {args.json}")

    return result


# ─────────────────────────────────────────────────────────────────────────────
def run_tests():
    """Run the full test suite."""
    from test_all import run_tests as _run
    success = _run()
    sys.exit(0 if success else 1)


# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Time Series Model Recommender",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    # parser.add_argument("--show-tests",action="store_true",help="Print all raw statistical test results")
    parser.add_argument("--demo",     action="store_true",  help="Run demo on all built-in scenarios")
    parser.add_argument("--test",     action="store_true",  help="Run test suite")
    parser.add_argument("--file",     type=str,             help="Path to CSV or Excel file")
    parser.add_argument("--target",   type=str,             help="Target column name to forecast")
    parser.add_argument("--datetime", type=str,             help="Datetime column name")
    parser.add_argument("--exog",     type=str,             help="Comma-separated exogenous column names")
    parser.add_argument("--freq",     type=str,             help="Frequency override (D/W/M/Q/Y/H)")
    parser.add_argument("--top",      type=int, default=3,  help="Number of top models to show (default 3)")
    parser.add_argument("--json",     type=str,             help="Save JSON report to this path")
    parser.add_argument("--verbose",  action="store_true",  help="Enable debug logging")

    args = parser.parse_args()
    setup_logging(args.verbose)

    if args.test:
        run_tests()
    elif args.demo:
        run_demo()
    elif args.file:
        run_file(args)
    else:
        parser.print_help()
        print("\n  Quick start:")
        print("    python main.py --demo")
        print("    python main.py --file data.csv --target sales")
        print("    python main.py --test")


if __name__ == "__main__":
    main()
