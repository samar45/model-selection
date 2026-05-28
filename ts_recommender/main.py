"""
Time Series Model Recommender — CLI entry point.

Usage
-----
# Analyse data only (Part 1 — statistical fingerprint + report):
python main.py --analyze --file data.csv --target sales

# Full pipeline — analysis + model recommendations (Part 1 + 2):
python main.py --file data.csv --target sales --top 3

# Save JSON report:
python main.py --file data.csv --target sales --json report.json

# Run demo on all 8 built-in synthetic scenarios:
python main.py --demo

# Run test suite:
python main.py --test

# Run benchmark test (9 engineered products):
python main.py --test-benchmark
"""
import sys
import io
import logging
import argparse
from pathlib import Path

# Force UTF-8 on Windows terminals (box-drawing chars, checkmarks)
if hasattr(sys.stdout, "buffer") and getattr(sys.stdout, "encoding", "").lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

# Make ts_recommender importable as a package when running from its own dir
sys.path.insert(0, str(Path(__file__).parent.parent))

from ts_recommender.config import LOG_LEVEL
from ts_recommender.analysis.fingerprint import Analyzer
from ts_recommender.ingestion.data_loader import DataLoader
from ts_recommender.selection.recommender import Recommender


def setup_logging(verbose: bool = False):
    level = logging.DEBUG if verbose else getattr(logging, LOG_LEVEL)
    logging.basicConfig(
        level  = level,
        format = "%(levelname)s │ %(name)s │ %(message)s",
    )


# ─────────────────────────────────────────────────────────────────────────────
def run_analyze(args):
    """Part 1 only: load data → statistical analysis → report."""
    loader   = DataLoader()
    analyzer = Analyzer()

    parsed = loader.load(
        source       = args.file,
        target_col   = args.target   if args.target   else None,
        datetime_col = args.datetime if args.datetime else None,
        exog_cols    = args.exog.split(",") if args.exog else None,
        frequency    = args.freq     if args.freq     else None,
    )
    report = analyzer.analyze(parsed)
    report.print_report()

    if args.json:
        report.to_json(args.json)
        print(f"\n  JSON report saved → {args.json}")

    return report


# ─────────────────────────────────────────────────────────────────────────────
def run_recommend(args):
    """Part 1 + 2: analysis + model recommendations."""
    rec    = Recommender(top_n=args.top)
    result = rec.recommend(
        source       = args.file,
        target_col   = args.target   if args.target   else None,
        datetime_col = args.datetime if args.datetime else None,
        exog_cols    = args.exog.split(",") if args.exog else None,
        frequency    = args.freq     if args.freq     else None,
    )
    result.print_report(top_n=args.top)

    if args.show_tests:
        print("\nRAW STATISTICAL TEST RESULTS\n")
        for name, test in result.fingerprint["raw_tests"].items():
            print(f"{name.upper()}")
            for k, v in test.items():
                if not hasattr(v, "__len__") or isinstance(v, (str, list)):
                    print(f"   {k}: {v}")
            print()

    if args.json:
        from ts_recommender.formatter import save_json
        save_json(result, args.json)
        print(f"\n  JSON report saved → {args.json}")

    return result


# ─────────────────────────────────────────────────────────────────────────────
def run_demo():
    """Run the recommender on all 8 built-in synthetic scenarios."""
    from ts_recommender.tests.generate_samples import (
        gen_monthly_seasonal, gen_daily_trending, gen_financial_garch,
        gen_multivariate_exog, gen_nonlinear_large, gen_intermittent_demand,
        gen_short_simple, gen_multi_seasonal,
    )

    scenarios = [
        ("Monthly Seasonal Sales",    gen_monthly_seasonal,    "sales",       None),
        ("Daily Trending Temperature",gen_daily_trending,      "temperature", None),
        ("Financial Returns (GARCH)", gen_financial_garch,     "returns",     None),
        ("Multivariate + Exogenous",  gen_multivariate_exog,   "demand",      None),
        ("Non-linear Large Dataset",  gen_nonlinear_large,     "value",       None),
        ("Intermittent Demand",       gen_intermittent_demand, "units",       None),
        ("Short Linear Revenue",      gen_short_simple,        "revenue",     None),
        ("Multi-seasonal Traffic",    gen_multi_seasonal,      "traffic",     None),
    ]

    rec = Recommender(top_n=3)
    for title, gen_fn, target, freq in scenarios:
        print(f"\n{'▶' * 3}  SCENARIO: {title}")
        path   = gen_fn()
        result = rec.recommend(path, target_col=target, frequency=freq)
        result.print_report(top_n=3)


# ─────────────────────────────────────────────────────────────────────────────
def run_tests():
    from ts_recommender.tests.test_suite import run_tests as _run
    success = _run()
    sys.exit(0 if success else 1)


def run_benchmark():
    from ts_recommender.tests.test_benchmark import run_benchmark as _run
    success = _run()
    sys.exit(0 if success else 1)


# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Time Series Model Recommender",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--analyze",        action="store_true", help="Part 1 only: statistical analysis + report")
    parser.add_argument("--demo",           action="store_true", help="Run demo on all 8 built-in scenarios")
    parser.add_argument("--test",           action="store_true", help="Run unit + integration test suite")
    parser.add_argument("--test-benchmark", action="store_true", help="Run 9-product benchmark test")
    parser.add_argument("--file",           type=str, help="Path to CSV or Excel file")
    parser.add_argument("--target",         type=str, help="Target column name to forecast")
    parser.add_argument("--datetime",       type=str, help="Datetime column name")
    parser.add_argument("--exog",           type=str, help="Comma-separated exogenous column names")
    parser.add_argument("--freq",           type=str, help="Frequency override (D/W/M/Q/Y/H)")
    parser.add_argument("--top",            type=int, default=3, help="Number of top models to show (default 3)")
    parser.add_argument("--json",           type=str, help="Save JSON report to this path")
    parser.add_argument("--show-tests",     action="store_true", help="Print raw statistical test values")
    parser.add_argument("--verbose",        action="store_true", help="Enable debug logging")

    args = parser.parse_args()
    setup_logging(args.verbose)

    if args.test:
        run_tests()
    elif args.test_benchmark:
        run_benchmark()
    elif args.demo:
        run_demo()
    elif args.file and args.analyze:
        run_analyze(args)
    elif args.file:
        run_recommend(args)
    else:
        parser.print_help()
        print("\n  Quick start:")
        print("    python main.py --analyze --file data.csv --target sales")
        print("    python main.py --file data.csv --target sales")
        print("    python main.py --demo")
        print("    python main.py --test")


if __name__ == "__main__":
    main()
