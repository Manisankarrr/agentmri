"""Write a static HTML page for a run dir, or a side-by-side page for two (original vs branch).

    python scripts/view.py runs/1b/weather-oslo-0
    python scripts/view.py runs/1b/weather-oslo-0 runs/1b_branches/weather-oslo-0-a1.0 --diff
"""

import argparse

from agentmri.view import view, view_diff


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="one run dir, or two with --diff")
    ap.add_argument("--diff", action="store_true", help="compare two runs side by side")
    ap.add_argument("--out", help="output HTML path (default: view.html in the run dir, diff.html in the second)")
    args = ap.parse_args()
    if len(args.runs) != (2 if args.diff else 1):
        ap.error("give one run dir, or two with --diff")
    print(view_diff(*args.runs, out=args.out) if args.diff else view(args.runs[0], out=args.out))


if __name__ == "__main__":
    main()
