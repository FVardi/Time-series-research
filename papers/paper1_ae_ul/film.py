"""Relative minimum film thickness for the Herning rig (Hamrock-Dowson; D309, oil properties D352).

Copy of harness/film.py as of D352 (2026-12-09), with harness.kappa.viscosity_at_temperature copied in, so the
paper folder does not depend on the harness (D356). Change both together, or record why they differ.

Hamrock & Dowson's minimum film thickness for an elliptical contact is
    h_min = 3.63 R_x U^0.68 G^0.49 W^-0.073 (1 - exp(-0.68 k)),
    U = eta_0 u / (E' R_x),  G = alpha E',  W = w / (E' R_x^2).
The rig's bearing, materials and roughness do not change, so R_x, E', k are constants,
the entrainment speed u is proportional to rpm and the ball load w to the radial load F.
What is left varies with the operating point and the oil:
    h_rel = (eta_0 n)^0.68 alpha^0.49 F^-0.073,
divided by its value at REFERENCE, so h_rel = 1 there (the reference only scales the label).
With fixed roughness, h_rel is also the relative lambda ratio (lambda = h_min / sigma).

Per oil (D352):
- eta_0(T) = rho(T) nu(T) [Pa s]; nu(T) from ASTM D341 through nu_40 and nu_100 (as kappa);
  rho(T) = rho_15 (1 - c (T - 15)), c measured on the oil's proxy.
- alpha(T) [1/GPa] = alpha_film of the proxy base oil (Villamayor et al. 2023, the coefficient
  Bair, Liu & Wang 2006 define for film-thickness formulas), with Roelands' temperature shape
      alpha(T) = k (ln eta_proxy(T) + 9.67),   eta_proxy in Pa s,
  k fitted to the proxy's alpha_film at 50 and 80 C. The proxy's own viscosity is used, not the
  oil's: Roelands overstates how alpha grows between viscosity grades, so alpha is not carried
  over to the (somewhat thicker) oils; this underestimates their alpha by 1-2 % (D352).
"""

import numpy as np


def viscosity_at_temperature(temp_c, nu_40, nu_100):
    """Kinematic viscosity in mm^2/s at temp_c (ASTM D341, Walther equation; copy of harness.kappa)."""
    t1, t2, t = 40.0 + 273.15, 100.0 + 273.15, temp_c + 273.15
    a1 = np.log10(np.log10(nu_40 + 0.7))
    a2 = np.log10(np.log10(nu_100 + 0.7))
    b = (a2 - a1) / (np.log10(t2) - np.log10(t1))
    a = a1 - b * np.log10(t1)
    return float(10.0 ** (10.0 ** (a + b * np.log10(t))) - 0.7)


# Exponents of Hamrock & Dowson's minimum film thickness (point contact).
EXP_SPEED, EXP_ALPHA, EXP_LOAD = 0.68, 0.49, -0.073

# Proxy base oils measured by Villamayor et al. (2023), Lubricants 11(2):55, at 0.1 MPa.
# nu_40, nu_100 [mm^2/s] and rho_5, rho_15, rho_100 [kg/m^3] (at 278.15, 288.15, 373.15 K): Table 1.
# alpha_50, alpha_80 [1/GPa]: alpha_film at 323.15 and 353.15 K, Table 8.
PROXIES = {
    "PARA#1": {"nu_40": 18.07, "nu_100": 3.807, "rho_5": 869.5, "rho_15": 863.3, "rho_100": 808.9,
               "alpha_50": 16.3, "alpha_80": 13.4},  # paraffinic mineral oil, low-viscosity grade
    "PAO4": {"nu_40": 17.76, "nu_100": 3.976, "rho_5": 825.2, "rho_15": 819.0, "rho_100": 765.3,
             "alpha_50": 13.8, "alpha_80": 11.8},
    "PAO16": {"nu_40": 116.4, "nu_100": 16.53, "rho_5": 843.9, "rho_15": 837.9, "rho_100": 786.6,
              "alpha_50": 15.4, "alpha_80": 13.4},
}

# Keys: the lubricant's product_name as recorded in the Herning file metadata (runs.lubricant).
# nu_40, nu_100 [mm^2/s]: datasheets in Documents/Data/AU Herning test rig, except where noted.
# rho_15 [kg/m^3]: the product's safety data sheet where it gives one (midpoint of its range), else the proxy (D352).
# proxy: the Villamayor base oil of the same chemistry and nearest viscosity grade (D309); gives alpha and c.
OILS = {
    "Keratech 22": {  # highly refined white mineral oil (Kerax TDS)
        "nu_40": 22.0,
        "nu_100": 4.29,  # not on the TDS or SDS: ASTM D2270 inverted at VI 100 (mineral oils 95-105; PARA#1 has 99) (D352)
        "rho_15": 845.0,  # Kerax SDS: 0.83-0.86 kg/l at 15 C
        "proxy": "PARA#1",
    },
    "Foodlube H1 Power 22": {  # ROCOL Foodlube Hi-Power 22, PAO (TDS issue 6, 10-17; same values in rev. 0825: VI 147)
        "nu_40": 21.8, "nu_100": 4.8,
        "rho_15": 819.0,  # SDS gives only "about 0.9": proxy PAO4 at 15 C
        "proxy": "PAO4",
    },
    "Foodlube High Torq 150": {  # ROCOL Foodlube Hi-Torque 150, PAO (TDS rev. 0825); key = product_name in the runs' metadata
        "nu_40": 150.0, "nu_100": 17.7,
        "rho_15": 855.0,  # ROCOL SDS (rev. 2026): relative density 0.85-0.86, temperature not stated
        "proxy": "PAO16",  # the thickest PAO measured; VG 150 is thicker
    },
}

# Operating point where h_rel = 1 (own choice, D309; only scales the label).
REFERENCE = {"oil": "Keratech 22", "rpm": 1000.0, "temp_c": 40.0, "load_kg": 60.0}

ROELANDS_LN_ETA_INF = 9.67  # -ln(6.31e-5 Pa s), Roelands' constant (Roelands 1966)


def oil_properties(lubricant):
    """The OILS entry of a lubricant; stops if the oil has no entry (no silent default)."""
    if lubricant not in OILS:
        raise KeyError(f"no oil properties for lubricant {lubricant!r}; add it to harness/film.py OILS")
    return OILS[lubricant]


def thermal_expansion(proxy):
    """c [1/K] of a proxy: its density loss from 5 to 100 C (Table 1) per kelvin, relative to 15 C."""
    p = PROXIES[proxy]
    return (p["rho_5"] - p["rho_100"]) / (95.0 * p["rho_15"])


def _eta(temp_c, nu_40, nu_100, rho_15, c):
    """Dynamic viscosity in Pa s: density times kinematic viscosity (ASTM D341)."""
    nu = viscosity_at_temperature(temp_c, nu_40, nu_100) * 1e-6  # mm^2/s -> m^2/s
    return rho_15 * (1 - c * (temp_c - 15)) * nu


def dynamic_viscosity(temp_c, lubricant):
    """eta_0 of the oil in Pa s at temp_c."""
    oil = oil_properties(lubricant)
    return _eta(temp_c, oil["nu_40"], oil["nu_100"], oil["rho_15"], thermal_expansion(oil["proxy"]))


def proxy_viscosity(temp_c, proxy):
    """eta of a proxy base oil in Pa s at temp_c (D341 reproduces its Table 1 within 1 % at 30-100 C)."""
    p = PROXIES[proxy]
    return _eta(temp_c, p["nu_40"], p["nu_100"], p["rho_15"], thermal_expansion(proxy))


def pressure_viscosity(temp_c, lubricant):
    """alpha_film in 1/GPa at temp_c: the proxy's Roelands curve k (ln eta_proxy + 9.67) (D352)."""
    proxy = oil_properties(lubricant)["proxy"]
    p = PROXIES[proxy]
    x = np.array([np.log(proxy_viscosity(t, proxy)) + ROELANDS_LN_ETA_INF for t in (50.0, 80.0)])
    k = x @ np.array([p["alpha_50"], p["alpha_80"]]) / (x @ x)  # least squares through the two measurements
    return float(k * (np.log(proxy_viscosity(temp_c, proxy)) + ROELANDS_LN_ETA_INF))


def _film(rpm, temp_c, load_kg, lubricant):
    """The part of h_min that varies on the rig (arbitrary units)."""
    eta = dynamic_viscosity(temp_c, lubricant)
    alpha = pressure_viscosity(temp_c, lubricant)
    return (eta * rpm) ** EXP_SPEED * alpha ** EXP_ALPHA * load_kg ** EXP_LOAD


def relative_film_thickness(rpm, temp_c, load_kg, lubricant):
    """h_min at the operating point divided by h_min at REFERENCE (dimensionless)."""
    r = REFERENCE
    return _film(rpm, temp_c, load_kg, lubricant) / _film(r["rpm"], r["temp_c"], r["load_kg"], r["oil"])
