#!/usr/bin/env python3
"""
Compute number density n [1/m^3] from Knudsen number Kn and characteristic length L [m],
using the hard-sphere mean free path relation.

Kn = lambda / L
lambda = 1 / (sqrt(2) * n * sigma)

Pure species:
    sigma = pi * d^2

Simple mixture (hard-sphere, approximate):
    sigma_eff = sum_i sum_j x_i x_j * pi * d_ij^2
    d_ij = (d_i + d_j)/2
    n_total = 1 / (sqrt(2) * lambda * sigma_eff)
    n_i = x_i * n_total
    rho = n_total * sum_i x_i * m_i
"""

import math
from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass(frozen=True)
class Species:
    diameter_m: float          # [m]
    molecular_mass_kg: float   # [kg per molecule]


# --- Given properties ---
SPECIES: Dict[str, Species] = {
    "N2": Species(diameter_m=4.17e-10, molecular_mass_kg=46.5e-27),
    "O2": Species(diameter_m=4.07e-10, molecular_mass_kg=53.12e-27),
}


def mean_free_path_from_kn(Kn: float, L: float) -> float:
    """lambda [m] from Kn and characteristic length L [m]."""
    if Kn <= 0.0 or L <= 0.0:
        raise ValueError("Kn and L must be positive.")
    return Kn * L


def number_density_pure(Kn: float, L: float, specie: str) -> Tuple[float, float]:
    """
    Pure species number density and mass density.

    Returns:
        n [1/m^3], rho [kg/m^3]
    """
    sp = SPECIES[specie]
    lam = mean_free_path_from_kn(Kn, L)
    sigma = math.pi * sp.diameter_m**2
    n = 1.0 / (math.sqrt(2.0) * lam * sigma)
    rho = n * sp.molecular_mass_kg
    return n, rho


def sigma_eff_mixture(mole_fractions: Dict[str, float], normalize: bool = True) -> Dict[str, float]:
    """
    Computes effective mixture collision cross section sigma_eff [m^2] using:
        sigma_eff = sum_i sum_j x_i x_j * pi * d_ij^2,  d_ij=(d_i+d_j)/2

    Returns a dict with:
        {"sigma_eff": ..., "x_sum_used": ...}
    """
    x = dict(mole_fractions)

    x_sum = sum(x.values())
    if x_sum <= 0.0:
        raise ValueError("Sum of mole fractions must be positive.")

    # If the provided composition doesn't sum to 1 (e.g., missing Ar/other),
    # this renormalizes to the included species only (N2/O2 in your case).
    if normalize:
        for k in x:
            x[k] /= x_sum
        x_sum_used = 1.0
    else:
        x_sum_used = x_sum  # used as-is

    # Build sigma_eff
    sigma_eff = 0.0
    keys = list(x.keys())
    for i in keys:
        di = SPECIES[i].diameter_m
        for j in keys:
            dj = SPECIES[j].diameter_m
            d_ij = 0.5 * (di + dj)
            sigma_ij = math.pi * d_ij**2
            sigma_eff += x[i] * x[j] * sigma_ij

    return {"sigma_eff": sigma_eff, "x_sum_used": x_sum_used}


def mixture_from_kn(Kn: float, L: float, mole_fractions: Dict[str, float], normalize: bool = True):
    """
    Mixture total number density + partial number densities + mass density.

    Returns dict with:
        lambda [m]
        n_total [1/m^3]
        n_i [1/m^3] (partials)
        rho [kg/m^3]
        sigma_eff [m^2]
        x_used (possibly normalized)
    """
    lam = mean_free_path_from_kn(Kn, L)

    # Normalize composition if requested
    x = dict(mole_fractions)
    x_sum = sum(x.values())
    if x_sum <= 0.0:
        raise ValueError("Sum of mole fractions must be positive.")
    if normalize:
        for k in x:
            x[k] /= x_sum

    se = sigma_eff_mixture(x, normalize=False)  # x already normalized if needed
    sigma_eff = se["sigma_eff"]

    n_total = 1.0 / (math.sqrt(2.0) * lam * sigma_eff)
    n_partials = {k: xk * n_total for k, xk in x.items()}

    mbar = sum(x[k] * SPECIES[k].molecular_mass_kg for k in x)
    rho = n_total * mbar

    return {
        "lambda_m": lam,
        "sigma_eff_m2": sigma_eff,
        "x_used": x,
        "n_total_1_per_m3": n_total,
        "n_partials_1_per_m3": n_partials,
        "rho_kg_per_m3": rho,
    }


if __name__ == "__main__":
    # --- Your compositions (note: these don’t sum to 1, so we renormalize to N2/O2 only) ---
    x_95km  = {"N2": 0.78685, "O2": 0.19719}
    x_105km = {"N2": 0.78187, "O2": 0.15280}

    # Example inputs (replace with your real Kn and characteristic length L)
    Kn_example = 0.0108
    L_example  = 2.5146  # e.g., your nose radius [m]

    print("=== Pure species examples ===")
    nN2, rhoN2 = number_density_pure(Kn_example, L_example, "N2")
    nO2, rhoO2 = number_density_pure(Kn_example, L_example, "O2")
    print(f"N2: n = {nN2:.6e} 1/m^3, rho = {rhoN2:.6e} kg/m^3")
    print(f"O2: n = {nO2:.6e} 1/m^3, rho = {rhoO2:.6e} kg/m^3")

    print("\n=== Mixture @ 95 km (renormalized to N2/O2 only) ===")
    out95 = mixture_from_kn(Kn_example, L_example, x_95km, normalize=True)
    print(f"lambda = {out95['lambda_m']:.6e} m")
    print(f"sigma_eff = {out95['sigma_eff_m2']:.6e} m^2")
    print(f"n_total = {out95['n_total_1_per_m3']:.6e} 1/m^3")
    print(f"rho = {out95['rho_kg_per_m3']:.6e} kg/m^3")
    print("partials:", {k: f"{v:.6e}" for k, v in out95["n_partials_1_per_m3"].items()})

    print("\n=== Mixture @ 105 km (renormalized to N2/O2 only) ===")
    out105 = mixture_from_kn(Kn_example, L_example, x_105km, normalize=True)
    print(f"lambda = {out105['lambda_m']:.6e} m")
    print(f"sigma_eff = {out105['sigma_eff_m2']:.6e} m^2")
    print(f"n_total = {out105['n_total_1_per_m3']:.6e} 1/m^3")
    print(f"rho = {out105['rho_kg_per_m3']:.6e} kg/m^3")
    print("partials:", {k: f"{v:.6e}" for k, v in out105["n_partials_1_per_m3"].items()})

