"""Utilities for converting gas-phase oxygen abundance to SSP metallicity.

These conversions treat oxygen abundance as a proxy for total metallicity and
assume solar abundance ratios. That is adequate for a controlled first-pass SSP
grid, but it is not a cluster-local abundance measurement.
"""

from __future__ import annotations

import math


SOLAR_OH12 = 8.69
Z_SUN = 0.014


def oxygen_abundance_to_logz(oh12, solar_oh12: float = SOLAR_OH12):
    """Return log10(Z/Zsun), approximating O/H as a total-Z proxy."""
    if oh12 is None:
        return math.nan
    try:
        if math.isnan(float(oh12)):
            return math.nan
    except TypeError:
        return math.nan
    return float(oh12) - solar_oh12


def oxygen_abundance_to_z_over_zsun(oh12, solar_oh12: float = SOLAR_OH12):
    """Return Z/Zsun from 12+log(O/H)."""
    logz = oxygen_abundance_to_logz(oh12, solar_oh12=solar_oh12)
    if math.isnan(logz):
        return math.nan
    return 10.0**logz


def oxygen_abundance_to_z(oh12, solar_oh12: float = SOLAR_OH12, z_sun: float = Z_SUN):
    """Return absolute mass fraction Z from 12+log(O/H)."""
    z_over_zsun = oxygen_abundance_to_z_over_zsun(oh12, solar_oh12=solar_oh12)
    if math.isnan(z_over_zsun):
        return math.nan
    return z_sun * z_over_zsun


def z_over_zsun_to_oxygen_abundance(z_over_zsun: float, solar_oh12: float = SOLAR_OH12) -> float:
    """Return the oxygen abundance equivalent for a chosen Z/Zsun scenario."""
    return solar_oh12 + math.log10(float(z_over_zsun))
