"""Digest of a flight journal for an LLM: phases with intent, a bounded table, events, outcome.

With --window it prints the estimator reports of one stretch in full resolution instead,
still bounded. Raw clouds never leave this process.
"""
import argparse
from pathlib import Path

from digest.events import flight_events
from digest.render import render_digest, render_window
from digest.windows import digest_table
from flightlog.journal import JOURNAL_FILE, read_journal

MAX_TABLE_ROWS = 60
MAX_EVENTS = 16
MAX_WINDOW_ROWS = 60
CHARS_PER_TOKEN = 3.0


def main() -> None:
    args = _parse_args()
    path = args.path / JOURNAL_FILE if args.path.is_dir() else args.path
    journal = read_journal(path)
    flights = [journal.flights[args.flight - 1]] if args.flight else journal.flights
    texts = []
    for flight in flights:
        if args.window:
            texts.append(render_window(journal, flight, args.window[0], args.window[1], MAX_WINDOW_ROWS))
        else:
            resolution, table = digest_table(flight, MAX_TABLE_ROWS)
            events, left_out = flight_events(flight, MAX_EVENTS)
            texts.append(render_digest(journal, flight, resolution, table, events, left_out))
    if journal.truncated:
        texts.append("note: the journal ends with a cut record")
    text = "\n\n".join(texts)
    print(text)
    print(f"({len(text)} chars, about {len(text) / CHARS_PER_TOKEN:.0f} tokens)")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help=f"session directory or its {JOURNAL_FILE}")
    parser.add_argument("--flight", type=int, help="1-based flight number (default: every flight)")
    parser.add_argument("--window", type=float, nargs=2, metavar=("FROM_S", "TO_S"),
                        help="full-resolution reports between these flight times instead of the digest")
    return parser.parse_args()


if __name__ == "__main__":
    main()
