#!/usr/bin/env python3
"""
plot_forceCoeffs.py

Parse OpenFOAM (incl. dsmcFoam+) log files and plot force coefficients vs time.

It looks for blocks like:

    Time = 0.00007
    ...
    forceCoeffs <name> execute:
        Coefficients
            Cm       : ...
            Cd       : ...
            Cl       : ...
            Cl(f)    : ...
            Cl(r)    : ...

By default it keeps the *last* forceCoeffs block for each distinct time value
(because DSMC logs often print multiple identical blocks per time).

Usage:
  python3 plot_forceCoeffs.py "log.dsmcFoam+"                     # save png + csv
  python3 plot_forceCoeffs.py log.dsmcFoam+ --show                # show interactively
  python3 plot_forceCoeffs.py log.dsmcFoam+ --coeffs Cd Cl Cm     # pick coeffs
  python3 plot_forceCoeffs.py log.dsmcFoam+ --reduce none         # plot every printed block
"""

from __future__ import annotations

import argparse
import csv
import math
import re
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt


TIME_RE = re.compile(r"^\s*Time\s*=\s*([0-9eE+\-\.]+)\s*$")
FC_START_RE = re.compile(r"forceCoeffs\b.*\bexecute:\s*$")
COEFF_LINE_RE = re.compile(r"^\s*([A-Za-z][A-Za-z0-9\(\)\/]*)\s*:\s*([0-9eE+\-\.]+)")


def parse_force_coeffs(log_path: Path) -> List[Dict[str, float]]:
    """
    Returns records like:
      {"time": 7e-05, "Cd": 1.67, "Cl": ..., "Cm": ..., "Cl(f)": ..., "Cl(r)": ...}

    Time is taken from the most recent 'Time = ...' line above each forceCoeffs block.
    """
    lines = log_path.read_text(errors="ignore").splitlines()

    current_time = None
    records: List[Dict[str, float]] = []

    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]

        mt = TIME_RE.match(line)
        if mt:
            try:
                current_time = float(mt.group(1))
            except ValueError:
                current_time = None
            i += 1
            continue

        if FC_START_RE.search(line):
            coeffs: Dict[str, float] = {}

            # Find the "Coefficients" header within a few lines
            j = i + 1
            while j < n and j <= i + 8 and "Coefficients" not in lines[j]:
                j += 1

            # Parse coefficient lines after "Coefficients"
            j += 1
            while j < n:
                l = lines[j]
                if l.strip() == "" or (not l.startswith("        ") and not l.startswith("\t")):
                    break

                mm = COEFF_LINE_RE.match(l)
                if mm:
                    key = mm.group(1)
                    try:
                        val = float(mm.group(2))
                        coeffs[key] = val
                    except ValueError:
                        pass
                j += 1

            if current_time is not None and coeffs:
                rec = {"time": current_time}
                rec.update(coeffs)
                records.append(rec)

            i = j
            continue

        i += 1

    return records


def reduce_records(records: List[Dict[str, float]], mode: str) -> List[Dict[str, float]]:
    """
    mode:
      - "last": keep last record for each unique time (default)
      - "mean": average numeric fields for each unique time
      - "none": keep all records
    """
    mode = mode.lower()
    if mode == "none":
        return records

    buckets: Dict[float, List[Dict[str, float]]] = {}
    for r in records:
        t = r.get("time")
        if t is None:
            continue
        buckets.setdefault(float(t), []).append(r)

    out: List[Dict[str, float]] = []
    for t in sorted(buckets.keys()):
        rs = buckets[t]
        if mode == "last":
            out.append(rs[-1])
        elif mode == "mean":
            keys = set().union(*[r.keys() for r in rs])
            keys.discard("time")
            rec = {"time": t}
            for k in keys:
                vals = [r.get(k) for r in rs if isinstance(r.get(k), (int, float))]
                if vals:
                    rec[k] = float(sum(vals) / len(vals))
            out.append(rec)
        else:
            raise ValueError(f"Unknown reduce mode: {mode}")
    return out


def write_csv(records: List[Dict[str, float]], out_csv: Path, coeffs: List[str]) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time"] + coeffs)
        for r in records:
            row = [r.get("time")]
            for c in coeffs:
                row.append(r.get(c, math.nan))
            w.writerow(row)

def drop_leading_zeros(records, coeffs, eps=1e-12):
    """
    Remove initial records where *all* selected coeffs are ~0 (|x|<=eps) or missing.
    Only trims the beginning (does NOT delete later zeros).
    """
    k = 0
    for r in records:
        vals = []
        for c in coeffs:
            v = r.get(c, None)
            if isinstance(v, (int, float)):
                vals.append(abs(float(v)))
        # if we have any coeff values and at least one is non-zero => stop trimming
        if vals and any(v > eps for v in vals):
            break
        # if coeffs missing or all ~0, keep trimming
        k += 1
    return records[k:]

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("log", type=Path, help="OpenFOAM log file (e.g., log.dsmcFoam+)")
    ap.add_argument("--coeffs", nargs="*", default=None,
                    help="Which coeffs to plot (default: auto from file, prioritizing Cd Cl Cm)")
    ap.add_argument("--reduce", choices=["last", "mean", "none"], default="last",
                    help="How to handle multiple forceCoeffs blocks at the same time")
    ap.add_argument("--save", type=Path, default=Path("forceCoeffs_vs_time.png"),
                    help="Output plot image path")
    ap.add_argument("--csv", type=Path, default=Path("forceCoeffs_vs_time.csv"),
                    help="Output CSV path")
    ap.add_argument("--show", action="store_true", help="Show interactive window instead of only saving")
    args = ap.parse_args()

    if not args.log.exists():
        raise SystemExit(f"Log file not found: {args.log}")

    raw = parse_force_coeffs(args.log)
    if not raw:
        raise SystemExit("No forceCoeffs blocks found. Check that your log prints 'forceCoeffs ... execute'.")

    recs = reduce_records(raw, args.reduce)

    all_keys = set().union(*[r.keys() for r in recs])
    all_keys.discard("time")

    if args.coeffs is None or len(args.coeffs) == 0:
        preferred = ["Cd", "Cl", "Cm", "Cl(f)", "Cl(r)"]
        coeffs = [k for k in preferred if k in all_keys] + sorted([k for k in all_keys if k not in preferred])
        if not coeffs:
            raise SystemExit("Parsed forceCoeffs blocks, but found no coefficient keys.")
    else:
        coeffs = args.coeffs
        missing = [c for c in coeffs if c not in all_keys]
        if missing:
            print(f"Warning: requested coeffs not present in file: {missing}")
            coeffs = [c for c in coeffs if c in all_keys]
            if not coeffs:
                raise SystemExit("None of the requested coeffs were found in the log.")
    
    recs = drop_leading_zeros(recs, coeffs, eps=1e-12)
    
    times = [float(r["time"]) for r in recs]
    plt.figure()
    for c in coeffs:
        vals = [float(r.get(c, math.nan)) for r in recs]
        plt.plot(times, vals, label=c)

    plt.xlabel("Time [s]")
    plt.ylabel("Force coefficients [-]")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    plt.savefig(args.save, dpi=200)
    write_csv(recs, args.csv, coeffs)

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()

