"""Fit the vertical model to calibrate flight logs.

Prints a short report; plots and CSV go to the output directory.
"""
import argparse
from datetime import datetime
from pathlib import Path

from flightlog.session import NOT_ANALYZED, read_vertical_records, session_dirs
from report.plots import plot_session
from report.summary import format_summary
from report.table import write_fits_csv
from vertical.reference import read_reference
from vertical.session_fit import fit_session

ANALYSIS_DIR = Path(__file__).resolve().parent
DEFAULT_REFERENCE = ANALYSIS_DIR.parent / "plant" / "models" / "active.json"
SKIPPED_SHOWN = 5


def main() -> None:
    args = _parse_args()
    reference_path = args.reference or (DEFAULT_REFERENCE if DEFAULT_REFERENCE.exists() else None)
    reference = read_reference(reference_path) if reference_path else None
    out_dir = args.out or ANALYSIS_DIR / "out" / datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)

    sessions = []
    skipped = []
    for session_dir in session_dirs(args.paths):
        for record in read_vertical_records(session_dir):
            if args.experiment and record.experiment != args.experiment:
                continue
            if record.status in NOT_ANALYZED and not args.all:
                skipped.append(f"{record.session_id} {record.status}")
                continue
            session = fit_session(record, reference)
            if session.segments:
                plot_session(session, out_dir / f"{record.session_id}.png")
            sessions.append(session)

    write_fits_csv(sessions, out_dir / "fits.csv")
    print(format_summary(sessions, reference, reference_path, out_dir))
    if skipped:
        shown = ", ".join(skipped[:SKIPPED_SHOWN]) + (f" and {len(skipped) - SKIPPED_SHOWN} more" if len(skipped) > SKIPPED_SHOWN else "")
        print(f"skipped {len(skipped)} flights that did not end as planned (--all includes them): {shown}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path, help="session directories or directories of sessions")
    parser.add_argument("--experiment", help="only sessions of this experiment, e.g. hover_trim")
    parser.add_argument("--reference", type=Path, help=f"plant model to compare with (default {DEFAULT_REFERENCE})")
    parser.add_argument("--out", type=Path, help="output directory (default analysis/out/<timestamp>)")
    parser.add_argument("--all", action="store_true", help="also fit flights that failed, were aborted or are unfinished")
    return parser.parse_args()


if __name__ == "__main__":
    main()
