"""Decide whether a newly trained model may be released.

Compares the candidate's held-out metrics with fixed limits and with the released model's metrics.
"""

import argparse
import json
import sys
from pathlib import Path

MIN_PR_AUC = 0.50
MAX_BRIER = 0.06
# Smaller changes than these are within the noise of an 11,000-employee test set.
PR_AUC_TOLERANCE = 0.02
IMPACT_RATIO_TOLERANCE = 0.10


def failures(candidate: dict, released: dict | None) -> list[str]:
    pr_auc, brier = candidate["test"]["pr_auc"], candidate["test"]["brier"]
    ratio = candidate["lowest_impact_ratio"]
    problems = []
    if pr_auc < MIN_PR_AUC:
        problems.append(f"PR-AUC {pr_auc:.3f} is below the minimum of {MIN_PR_AUC}")
    if brier > MAX_BRIER:
        problems.append(f"Brier score {brier:.3f} is above the maximum of {MAX_BRIER}")
    if released:
        old_pr_auc, old_ratio = released["test"]["pr_auc"], released["lowest_impact_ratio"]
        if pr_auc < old_pr_auc - PR_AUC_TOLERANCE:
            problems.append(f"PR-AUC fell from {old_pr_auc:.3f} to {pr_auc:.3f}")
        if ratio < old_ratio - IMPACT_RATIO_TOLERANCE:
            problems.append(f"lowest group impact ratio fell from {old_ratio:.2f} to {ratio:.2f}")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, default=Path("artifacts/metrics.json"))
    parser.add_argument(
        "--released", help="metrics.json of the released model, or - to read it from stdin"
    )
    args = parser.parse_args()

    candidate = json.loads(args.candidate.read_text())
    released = None
    if args.released:
        text = sys.stdin.read() if args.released == "-" else Path(args.released).read_text()
        released = json.loads(text) if text.strip() else None

    print("Compared with:", "the released model" if released else "fixed limits only")
    print(f"PR-AUC {candidate['test']['pr_auc']:.3f}, Brier {candidate['test']['brier']:.3f}")
    if candidate["lowest_impact_ratio"] < 0.8:
        print(
            f"Warning: a group's impact ratio is {candidate['lowest_impact_ratio']:.2f}, under 0.8"
        )
    if problems := failures(candidate, released):
        raise SystemExit("Not released: " + "; ".join(problems))
    print("Passed")


if __name__ == "__main__":
    main()
