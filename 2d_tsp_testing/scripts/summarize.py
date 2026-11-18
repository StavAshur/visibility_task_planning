#!/usr/bin/env python3
"""Summarize a tsp2d results.csv, one line per algorithm.

    summarize.py <output_dir>/results.csv

Columns: number of valid runs, invalid runs, mean and standard deviation of
the tour cost, mean GAP to the best valid tour of the same seed (in percent;
0 means it always matched the best algorithm), the number of seeds on which it
was best (ties count for everyone tied), mean stops, and mean runtime in ms.

The gap is relative to the best algorithm IN THIS RUN, not to the optimum.
"""
import csv
import math
import sys
from collections import OrderedDict, defaultdict

TIE = 1e-9


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: summarize.py <results.csv>")
    with open(sys.argv[1]) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit("summarize.py: error: %s has no rows" % sys.argv[1])

    best = {}
    for r in rows:
        if r["valid"] == "1":
            c = float(r["cost"])
            best[r["seed"]] = min(best.get(r["seed"], c), c)

    stats = OrderedDict()
    for r in rows:
        s = stats.setdefault(r["algorithm"], defaultdict(list))
        if r["valid"] != "1":
            s["invalid"].append(1)
            continue
        c = float(r["cost"])
        b = best[r["seed"]]
        s["cost"].append(c)
        s["gap"].append(100.0 * (c - b) / b if b > 0 else 0.0)
        s["wins"].append(1 if c <= b * (1 + TIE) else 0)
        s["stops"].append(int(r["num_stops"]))
        s["ms"].append(1e3 * float(r["seconds"]))

    def mean(v):
        return sum(v) / len(v) if v else float("nan")

    def std(v):
        if len(v) < 2:
            return 0.0
        m = mean(v)
        return math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))

    head = "%-22s %5s %7s %10s %9s %8s %5s %6s %9s" % (
        "algorithm", "valid", "invalid", "mean cost", "std", "gap %", "best", "stops", "ms")
    print(head)
    print("-" * len(head))
    for name, s in stats.items():
        print("%-22s %5d %7d %10.3f %9.3f %8.2f %5d %6.1f %9.3f" % (
            name, len(s["cost"]), len(s["invalid"]), mean(s["cost"]), std(s["cost"]),
            mean(s["gap"]), sum(s["wins"]), mean(s["stops"]), mean(s["ms"])))


if __name__ == "__main__":
    main()
