#!/usr/bin/env python3
import argparse
import os
import numpy as np
import matplotlib.pyplot as plt

def main():
    ap = argparse.ArgumentParser(description="Plot OpenFOAM sampled .xy data (x, y1, y2, ...).")
    ap.add_argument("file", help="Path to .xy file (e.g., line_rhoN_N2_rhoN_O2.xy)")
    ap.add_argument("--yscale", choices=["linear", "log"], default="log",
                    help="Y-axis scale (default: log)")
    ap.add_argument("--save", default="",
                    help="If set, save figure to this path (png/pdf/etc) instead of showing")
    args = ap.parse_args()

    data = np.loadtxt(args.file)
    if data.ndim != 2 or data.shape[1] < 2:
        raise SystemExit(f"Expected at least 2 columns (x + y...). Got shape {data.shape}.")

    x = data[:, 0]
    ys = data[:, 1:]

    # Make labels from filename: line_A_B_C.xy -> A, B, C
    base = os.path.basename(args.file)
    name = os.path.splitext(base)[0]
    parts = name.split("_")
    # If file starts with "line_", drop that
    if parts and parts[0] == "line":
        parts = parts[1:]
    labels = parts if len(parts) == ys.shape[1] else [f"col{i+2}" for i in range(ys.shape[1])]

    plt.figure()
    for i in range(ys.shape[1]):
        plt.plot(x, ys[:, i], label=labels[i])

    plt.xlabel("Length(m)")
    plt.ylabel("Number Density(1/m^3)")
    plt.yscale(args.yscale)
    plt.grid(True, which="both", linestyle="--", linewidth=0.5)
    plt.legend()
    plt.tight_layout()

    if args.save:
        plt.savefig(args.save, dpi=200)
    else:
        plt.show()

if __name__ == "__main__":
    main()

