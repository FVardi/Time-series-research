"""Relative minimum film thickness for the Herning rig (Hamrock-Dowson; D309).

Hamrock & Dowson's minimum film thickness for an elliptical contact is
    h_min = 3.63 R_x U^0.68 G^0.49 W^-0.073 (1 - exp(-0.68 k)),
    U = eta_0 u / (E' R_x),  G = alpha E',  W = w / (E' R_x^2).
The rig's bearing, materials and roughness do not change, so R_x, E', k are constants,
the entrainment speed u is proportional to rpm and the ball load w to the radial load F.
What is left varies with the operating point and the oil:
    h_rel = (eta_0 n)^0.68 alpha^0.49 F^-0.073,
divided by its value at REFERENCE, so h_rel = 1 there (the reference only scales the label).
With fixed roughness, h_rel is also the relative lambda ratio (lambda = h_min / sigma).

Per oil: eta_0(T) = rho(T) nu(T) [Pa s], nu(T) from ASTM D341 through nu_40 and nu_100 (as kappa);
alpha(T) [1/GPa] exponential in T through two measured alpha* values (alpha* is the
pressure-viscosity coefficient Hamrock-Dowson use).
"""

import numpy as np

from harness.kappa import viscosity_at_temperature

# Exponents of Hamrock & Dowson's minimum film thickness (point contact).
EXP_SPEED, EXP_ALPHA, EXP_LOAD = 0.68, 0.49, -0.073

# Keys: the lubricant's product_name as recorded in the Herning file metadata (runs.lubricant).
# nu_40, nu_100 [mm^2/s]: datasheets in Documents/Data/AU Herning test rig, except where noted.
# rho_15 [kg/m^3]: none of the datasheets gives one; values below are estimates (D309).
# alpha_50, alpha_80 [1/GPa]: alpha* at 50 and 80 C measured by Villamayor et al. (2023),
#   Lubricants 11(2):55, Table 8, for the closest base oil they measured (D309).
OILS = {
    "Keratech 22": {  # highly refined white mineral oil (Kerax TDS)
        "nu_40": 22.0,
        "nu_100": 4.1,  # not on the TDS; the harness's existing value (MSSP fallback, labels.HERNING, D55)
        "rho_15": 860.0,  # estimate: comparable VG 22 white oils have 854-862 kg/m^3
        "alpha_50": 15.2, "alpha_80": 12.8,  # paraffinic oil PARA#1 (about 20 mm^2/s at 40 C)
    },
    "Foodlube H1 Power 22": {  # ROCOL Foodlube Hi-Power 22, PAO (TDS issue 6, 10-17)
        "nu_40": 21.8, "nu_100": 4.8,
        "rho_15": 830.0,  # estimate: typical for a low-viscosity PAO
        "alpha_50": 13.2, "alpha_80": 11.0,  # PAO4
    },
    "Foodlube High Torq 150": {  # ROCOL Foodlube Hi-Torque 150, PAO (TDS rev. 0825); key = product_name in the runs' metadata
        "nu_40": 150.0, "nu_100": 17.7,
        "rho_15": 850.0,  # estimate: typical for a VG 150 PAO
        "alpha_50": 14.6, "alpha_80": 12.8,  # PAO16 (the thickest PAO measured; VG 150 is thicker, so alpha is likely a little low)
    },
}

THERMAL_EXPANSION_PER_K = 6.5e-4  # rho(T) = rho_15 (1 - c (T - 15)); a typical value for lubricating oils (estimate, D309)

# Operating point where h_rel = 1 (own choice, D309; only scales the label).
REFERENCE = {"oil": "Keratech 22", "rpm": 1000.0, "temp_c": 40.0, "load_kg": 60.0}


def oil_properties(lubricant):
    """The OILS entry of a lubricant; stops if the oil has no entry (no silent default)."""
    if lubricant not in OILS:
        raise KeyError(f"no oil properties for lubricant {lubricant!r}; add it to harness/film.py OILS")
    return OILS[lubricant]


def dynamic_viscosity(temp_c, lubricant):
    """eta_0 in Pa s at temp_c: density times kinematic viscosity."""
    oil = oil_properties(lubricant)
    nu = viscosity_at_temperature(temp_c, oil["nu_40"], oil["nu_100"]) * 1e-6  # mm^2/s -> m^2/s
    rho = oil["rho_15"] * (1 - THERMAL_EXPANSION_PER_K * (temp_c - 15))
    return rho * nu


def pressure_viscosity(temp_c, lubricant):
    """alpha* in 1/GPa at temp_c: exponential in T through the values at 50 and 80 C (extrapolated outside)."""
    oil = oil_properties(lubricant)
    rate = np.log(oil["alpha_50"] / oil["alpha_80"]) / 30.0  # per kelvin
    return float(oil["alpha_50"] * np.exp(-rate * (temp_c - 50.0)))


def _film(rpm, temp_c, load_kg, lubricant):
    """The part of h_min that varies on the rig (arbitrary units)."""
    eta = dynamic_viscosity(temp_c, lubricant)
    alpha = pressure_viscosity(temp_c, lubricant)
    return (eta * rpm) ** EXP_SPEED * alpha ** EXP_ALPHA * load_kg ** EXP_LOAD


def relative_film_thickness(rpm, temp_c, load_kg, lubricant):
    """h_min at the operating point divided by h_min at REFERENCE (dimensionless)."""
    r = REFERENCE
    return _film(rpm, temp_c, load_kg, lubricant) / _film(r["rpm"], r["temp_c"], r["load_kg"], r["oil"])
