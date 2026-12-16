"""Compare Project 1 audit methods using an existing metrics.csv."""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


DEFAULT_METRICS = (
    Path(__file__).resolve().parent / "results/project1_audit_development/metrics.csv"
)
METHODS = {
    "student": "Student",
    "random": "Random",
    "uncertainty": "Uncertainty",
    "error_score": "Error score",
}
METRICS = (
    ("balanced_accuracy", "Balanced accuracy (%)", 100, "%"),
    ("wrong_labels_found", "Wrong labels found", 1, ""),
)
ROW_FORMAT = "{:<12} {:>6} {:>6}" + " {:>12}" * len(METHODS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", nargs="?", type=Path, default=DEFAULT_METRICS)
    args = parser.parse_args()

    groups = defaultdict(dict)
    try:
        with args.metrics.open(newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                method = row["method"]
                if method in METHODS:
                    key = (row["scenario"], int(row["budget"]), method)
                    seed = int(row["seed"])
                    if seed in groups[key]:
                        parser.error(f"Duplicate row for {key} and seed {seed}.")
                    groups[key][seed] = {metric: float(row[metric]) for metric, *_ in METRICS}
    except OSError as error:
        parser.error(str(error))
    except (KeyError, ValueError):
        parser.error("Expected a Project 1 metrics.csv from run.py.")

    if not any(method == "student" for _, _, method in groups):
        parser.error("No student results. Run Project 1 with --include-student.")

    cases = sorted({(scenario, budget) for scenario, budget, _ in groups})
    for scenario, budget in cases:
        student_seeds = groups[scenario, budget, "student"].keys()
        if not student_seeds or any(
            groups[scenario, budget, method].keys() != student_seeds
            for method in METHODS
        ):
            parser.error(f"Methods must use the same seeds for {scenario}, budget {budget}.")

    for metric, title, scale, suffix in METRICS:
        print(f"\n{title} (mean across seeds)")
        print(ROW_FORMAT.format("Scenario", "Budget", "Seeds", *METHODS.values()))
        totals = [Counter() for _ in METHODS]
        for scenario, budget in cases:
            scores = [
                round(
                    scale * mean(row[metric] for row in groups[scenario, budget, method].values()),
                    2,
                )
                for method in METHODS
            ]
            best = max(scores)
            best_marker = "*" if scores.count(best) == 1 else "="
            markers = [best_marker if score == best else "" for score in scores]
            for counts, marker in zip(totals, markers):
                counts[marker] += 1
            cells = [
                f"{score:.2f}{suffix}{marker}"
                for score, marker in zip(scores, markers)
            ]
            seed_count = len(groups[scenario, budget, "student"])
            print(ROW_FORMAT.format(scenario, budget, seed_count, *cells))
        records = [f"{counts['*']}/{counts['=']}/{counts['']}" for counts in totals]
        print(ROW_FORMAT.format("Win/Tie/Loss", "", "", *records))

    print("\n* Sole best   = Tied for best (at displayed precision)")


if __name__ == "__main__":
    main()
