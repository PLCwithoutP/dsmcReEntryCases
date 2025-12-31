#!/usr/bin/env python3
import argparse
import numpy as np
import matplotlib.pyplot as plt

AVOGADRO = 6.02214076e23  # 1/mol (exact SI)

def main():
    ap = argparse.ArgumentParser(
        description="Plot mole fractions from OpenFOAM .xy number-density sampling output."
    )
    ap.add_argument("file", help="Path to .xy file (columns: x, N_N2, N_O2)")
    ap.add_argument("--Rn", type=float, default=6.0350, help="Wall curvature radius R_n (default: 6.0350)")
    ap.add_argument("--save", default="", help="If set, save figure to this path instead of showing")
    args = ap.parse_args()

    data = np.loadtxt(args.file)
    if data.ndim != 2 or data.shape[1] < 3:
        raise SystemExit(f"Expected at least 3 columns (x, N_N2, N_O2). Got shape {data.shape}.")

    x = data[:, 0]
    N_N2 = data[:, 1]  # number density (e.g., 1/m^3)
    N_O2 = data[:, 2]

    # Dimensionless length
    x_dim = x / args.Rn

    # Convert number density -> molar concentration (mol/m^3)
    c_N2 = N_N2 / AVOGADRO
    c_O2 = N_O2 / AVOGADRO

    # Total mixture moles (per volume), then mole fractions
    c_tot = c_N2 + c_O2
    # Avoid division-by-zero in any empty regions
    with np.errstate(divide="ignore", invalid="ignore"):
        X_N2 = np.where(c_tot > 0.0, c_N2 / c_tot, np.nan)
        X_O2 = np.where(c_tot > 0.0, c_O2 / c_tot, np.nan)

    plt.figure()
    plt.plot(x_dim, X_N2, label=r"N$_2$")
    plt.plot(x_dim, X_O2, label=r"O$_2$")

    plt.xlabel("Dimensionless Length")
    plt.ylabel("Mole Fractions")
    plt.ylim(0.0, 1.0)
    plt.grid(True, linestyle="--", linewidth=0.5)
    plt.legend()
    plt.tight_layout()

    if args.save:
        plt.savefig(args.save, dpi=200)
    else:
        plt.show()

if __name__ == "__main__":
    main()

