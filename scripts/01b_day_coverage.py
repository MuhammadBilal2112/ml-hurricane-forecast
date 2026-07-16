"""
Phase 1b — Day coverage audit.

Phase 1 showed that for Jan 2023, four variables miss day 1 while two cover
all 31 days. This script scans every monthly CSV for years 2023-2025 across
all 6 variables and reports per-file (min_day, max_day), then summarises
which variables systematically miss the first or last day of the month.

Only the 'day' column is read (usecols) so this stays fast.

Run: python scripts/01b_day_coverage.py
"""

from calendar import monthrange
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"

VARIABLES = {
    "Rainf_tavg": "Rainf_tavg",
    "Wind_f_inst": "Wind_f_inst",
    "Psurf_f_inst": "Psurf_f_inst",
    "SWdown_f_tavg": "SWdown_f_tavg",
    "LWdown_f_tavg": "LWdown_f_tavg",
    "Wind_dir_p1000": "Wind_dir_p1000",
}

YEARS = [2023, 2024, 2025]
MONTHS = list(range(1, 13))


def scan_variable(folder_name: str, var_name: str) -> list[dict]:
    """Return per-file rows: {year, month, exists, min_day, max_day, expected_last, missing_first, missing_last}."""
    folder = RAW_DIR / folder_name
    rows: list[dict] = []
    for year in YEARS:
        for month in MONTHS:
            fname = f"{var_name}_{year}_{month}.csv"
            fpath = folder / fname
            row = {"year": year, "month": month, "exists": fpath.exists()}
            if not fpath.exists():
                rows.append(row)
                continue
            df = pd.read_csv(fpath, usecols=["day"])
            days = df["day"].unique()
            min_d = int(days.min())
            max_d = int(days.max())
            expected_last = monthrange(year, month)[1]
            row.update(
                {
                    "min_day": min_d,
                    "max_day": max_d,
                    "expected_last": expected_last,
                    "missing_first": min_d != 1,
                    "missing_last": max_d != expected_last,
                    "n_unique_days": len(days),
                }
            )
            rows.append(row)
    return rows


def main() -> None:
    print(f"Scanning day coverage in: {RAW_DIR}")
    print(f"Years: {YEARS}, Months: 1..12")
    print()

    all_results: dict[str, list[dict]] = {}
    for folder_name, var_name in VARIABLES.items():
        print(f"--- {var_name} ---")
        results = scan_variable(folder_name, var_name)
        all_results[var_name] = results

        # Per-file table
        for r in results:
            if not r["exists"]:
                print(f"  {r['year']}-{r['month']:02d}: MISSING FILE")
                continue
            tag = ""
            if r["missing_first"] and r["missing_last"]:
                tag = "  <-- missing first AND last"
            elif r["missing_first"]:
                tag = "  <-- missing first day"
            elif r["missing_last"]:
                tag = "  <-- missing last day"
            print(
                f"  {r['year']}-{r['month']:02d}: "
                f"days [{r['min_day']:>2}..{r['max_day']:>2}] "
                f"(expected last={r['expected_last']:>2}, "
                f"unique_days={r['n_unique_days']:>2}){tag}"
            )
        print()

    # Summary across all variables
    print("=" * 78)
    print("SUMMARY")
    print("=" * 78)

    # Existence
    print("\nFile counts (existing / 36 expected):")
    for var, rows in all_results.items():
        n_exist = sum(1 for r in rows if r["exists"])
        print(f"  {var:<18} {n_exist}/36")

    # Missing first day
    print("\nMonths missing day 1 (per variable):")
    for var, rows in all_results.items():
        miss = [(r["year"], r["month"]) for r in rows if r.get("missing_first")]
        n_present = sum(1 for r in rows if r["exists"])
        print(f"  {var:<18} {len(miss)}/{n_present} months  "
              f"({'ALL' if n_present and len(miss) == n_present else 'some'})")
        if 0 < len(miss) <= 6:
            print(f"    -> {miss}")

    # Missing last day
    print("\nMonths missing the last day (per variable):")
    for var, rows in all_results.items():
        miss = [(r["year"], r["month"], r["max_day"], r["expected_last"]) for r in rows if r.get("missing_last")]
        n_present = sum(1 for r in rows if r["exists"])
        if not miss:
            print(f"  {var:<18} 0/{n_present}")
        else:
            print(f"  {var:<18} {len(miss)}/{n_present} months")
            for y, m, got, exp in miss[:12]:
                print(f"    {y}-{m:02d}: max_day={got}, expected={exp}")
            if len(miss) > 12:
                print(f"    ... and {len(miss) - 12} more")

    print("\nDone.")


if __name__ == "__main__":
    main()
