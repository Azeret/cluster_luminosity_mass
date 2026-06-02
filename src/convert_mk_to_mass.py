#!/usr/bin/env python
"""Convert brightest-cluster Ks magnitudes to age- and metallicity-dependent masses."""

from __future__ import annotations

import argparse
import contextlib
import io
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from metallicity_utils import (
    SOLAR_OH12,
    Z_SUN,
    oxygen_abundance_to_logz,
    oxygen_abundance_to_z,
    oxygen_abundance_to_z_over_zsun,
    z_over_zsun_to_oxygen_abundance,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / "outputs" / ".matplotlib"))

DEFAULT_CLUSTER_DATA = PROJECT_ROOT / "data" / "randriamanakoto2013_brightest_clusters.csv"
DEFAULT_METALLICITY_DATA = PROJECT_ROOT / "data" / "sunbird_host_metallicity_compilation.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs" / "randriamanakoto2013_cluster_masses_with_metallicity.csv"
DEFAULT_METALLICITY_SUMMARY = PROJECT_ROOT / "outputs" / "metallicity_adopted_summary.csv"
DEFAULT_SENSITIVITY_OUTPUT = PROJECT_ROOT / "outputs" / "mass_sensitivity_to_age_and_z.csv"

DEFAULT_AGES_MYR = (5.0, 10.0, 30.0, 100.0)
DEFAULT_MODEL_MASS_MSUN = 1.0e6
M_K_SUN_2MASS = 3.27
FALLBACK_ML_K = {5.0: 0.01, 10.0: 0.03, 30.0: 0.08, 100.0: 0.25}
SYSTEMATIC_Z_GRID = (0.5, 1.0, 2.0)
USABLE_METALLICITY_FLAGS = {"A", "B", "C"}
COMMON_KS_FILTERS = ("2mass,Ks", "naco,Ks", "nirc2,Ks", "hawki,Ks", "ukirt,K", "Johnson_Glass,K")


@dataclass(frozen=True)
class ModelKey:
    age_myr: float
    z_over_zsun: float


@dataclass
class ModelMagnitude:
    age_myr: float
    z_over_zsun: float
    logz_over_zsun: float
    metallicity: float
    m_k_model: float
    model_mass_msun: float
    method: str
    filter_name: str
    mass_label: str
    note: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert Randriamanakoto+2013 brightest-cluster Ks magnitudes to masses.")
    parser.add_argument("--cluster-data", type=Path, default=DEFAULT_CLUSTER_DATA)
    parser.add_argument("--metallicity-data", type=Path, default=DEFAULT_METALLICITY_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--metallicity-summary", type=Path, default=DEFAULT_METALLICITY_SUMMARY)
    parser.add_argument("--sensitivity-output", type=Path, default=DEFAULT_SENSITIVITY_OUTPUT)
    parser.add_argument("--ages-myr", type=float, nargs="+", default=list(DEFAULT_AGES_MYR))
    parser.add_argument("--systematic-z-grid", type=float, nargs="+", default=list(SYSTEMATIC_Z_GRID))
    parser.add_argument("--a-k", type=float, default=0.0, help="Internal Ks extinction correction in mag.")
    parser.add_argument("--model-mass", type=float, default=DEFAULT_MODEL_MASS_MSUN)
    parser.add_argument("--filter", default=None, help="SPISEA filter string override, e.g. 2mass,Ks.")
    parser.add_argument("--iso-dir", type=Path, default=PROJECT_ROOT / "outputs" / "spisea_isochrones")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force-fallback", action="store_true")
    parser.add_argument("--print-filters", action="store_true")
    return parser.parse_args()


def list_local_spisea_filters() -> list[str]:
    roots: list[Path] = []
    try:
        import spisea  # type: ignore

        roots.append(Path(spisea.__file__).resolve().parents[1] / "filt_func")
    except Exception:
        pass

    local_root = PROJECT_ROOT / "SPISEA" / "filt_func"
    if local_root.exists():
        roots.append(local_root)

    found: list[str] = []
    for root in roots:
        if not root.exists():
            continue
        for directory in sorted(root.iterdir()):
            if not directory.is_dir():
                continue
            for file_path in sorted(directory.glob("*")):
                if file_path.suffix.lower() not in {".dat", ".txt"}:
                    continue
                stem = file_path.stem
                if "ks" in stem.lower() or stem.lower() in {"k", "kp"}:
                    found.append(f"{directory.name},{stem}")
    return sorted(set(found))


def choose_spisea_filter(filter_override: str | None, print_filters: bool) -> str:
    if filter_override:
        return filter_override
    available = set(list_local_spisea_filters())
    if print_filters and available:
        print("Candidate local SPISEA K/Ks filters:")
        for name in sorted(available):
            print(f"  {name}")
    for candidate in COMMON_KS_FILTERS:
        if not available or candidate in available:
            return candidate
    return "2mass,Ks"


def adopt_metallicities(metallicity_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for _, row in metallicity_df.iterrows():
        raw_oh = row.get("oxygen_abundance_12logOH")
        raw_flag = str(row.get("quality_flag", "E")).strip() or "E"
        raw_oh_float = pd.to_numeric(pd.Series([raw_oh]), errors="coerce").iloc[0]
        use_host_proxy = raw_flag in USABLE_METALLICITY_FLAGS and pd.notna(raw_oh_float)

        adopted_oh = float(raw_oh_float) if use_host_proxy else SOLAR_OH12
        adopted_flag = raw_flag if use_host_proxy else "E"
        logz = oxygen_abundance_to_logz(adopted_oh)
        z_over_zsun = oxygen_abundance_to_z_over_zsun(adopted_oh)
        z_abs = oxygen_abundance_to_z(adopted_oh)

        base_note = str(row.get("notes", "")).strip()
        if use_host_proxy:
            notes = f"{base_note}; adopted host-galaxy O/H as young-cluster metallicity proxy"
        else:
            notes = f"{base_note}; adopted solar fallback, not a measured cluster metallicity"

        rows.append(
            {
                "component_group": row["component_group"],
                "matched_name": row.get("matched_name", ""),
                "oxygen_abundance_12logOH": adopted_oh,
                "input_oxygen_abundance_12logOH": raw_oh_float,
                "logZ_over_Zsun": logz,
                "Z_over_Zsun": z_over_zsun,
                "Z": z_abs,
                "quality_flag": adopted_flag,
                "input_quality_flag": raw_flag,
                "source": row.get("metallicity_source", ""),
                "metallicity_reference": row.get("metallicity_reference", ""),
                "metallicity_basis": row.get("metallicity_basis", ""),
                "notes": notes,
            }
        )
    return pd.DataFrame(rows)


def integrated_mag_from_star_table(table, mag_column: str) -> float:
    mags = np.asarray(table[mag_column], dtype=float)
    finite = np.isfinite(mags)
    if finite.sum() == 0:
        raise RuntimeError(f"No finite stellar magnitudes in SPISEA column {mag_column}.")
    return float(-2.5 * np.log10(np.sum(10.0 ** (-0.4 * mags[finite]))))


def _powerlaw_integral(m1: float, m2: float, exponent: float) -> float:
    if m2 <= m1:
        return 0.0
    if abs(exponent + 1.0) < 1.0e-12:
        return math.log(m2 / m1)
    return (m2 ** (exponent + 1.0) - m1 ** (exponent + 1.0)) / (exponent + 1.0)


def _kroupa_segments() -> list[tuple[float, float, float, float]]:
    """Return continuous Kroupa-like IMF segments as (lo, hi, alpha, coeff)."""
    limits = [0.08, 0.5, 1.0, 150.0]
    alphas = [1.3, 2.3, 2.3]
    coeffs = [1.0]
    coeffs.append(coeffs[-1] * limits[1] ** (alphas[1] - alphas[0]))
    coeffs.append(coeffs[-1] * limits[2] ** (alphas[2] - alphas[1]))
    return [(limits[i], limits[i + 1], alphas[i], coeffs[i]) for i in range(len(alphas))]


def _kroupa_mass_integral(m_min: float = 0.08, m_max: float = 150.0) -> float:
    total = 0.0
    for lo, hi, alpha, coeff in _kroupa_segments():
        seg_lo = max(lo, m_min)
        seg_hi = min(hi, m_max)
        if seg_hi > seg_lo:
            total += coeff * _powerlaw_integral(seg_lo, seg_hi, 1.0 - alpha)
    return total


def _kroupa_number_integral(m1: float, m2: float) -> float:
    total = 0.0
    for lo, hi, alpha, coeff in _kroupa_segments():
        seg_lo = max(lo, m1)
        seg_hi = min(hi, m2)
        if seg_hi > seg_lo:
            total += coeff * _powerlaw_integral(seg_lo, seg_hi, -alpha)
    return total


def integrated_mag_from_isochrone_imf(iso, mag_column: str, model_mass_msun: float) -> float:
    """Deterministically integrate SPISEA isochrone flux over a Kroupa IMF.

    This avoids stochastic resolved-cluster sampling. The luminosity is
    normalized to the requested initial formed mass over 0.08--150 Msun.
    """
    masses = np.asarray(iso.points["mass"], dtype=float)
    mags = np.asarray(iso.points[mag_column], dtype=float)
    order = np.argsort(masses)
    masses = masses[order]
    mags = mags[order]
    finite = np.isfinite(masses) & np.isfinite(mags)
    masses = masses[finite]
    mags = mags[finite]
    if len(masses) < 2:
        raise RuntimeError(f"Not enough finite SPISEA isochrone points in {mag_column}.")

    edges = np.empty(len(masses) + 1)
    edges[1:-1] = 0.5 * (masses[:-1] + masses[1:])
    edges[0] = max(0.08, masses[0] - 0.5 * (masses[1] - masses[0]))
    edges[-1] = min(150.0, masses[-1] + 0.5 * (masses[-1] - masses[-2]))

    imf_mass_norm = _kroupa_mass_integral()
    flux_per_unit_coeff = 0.0
    for mass, mag, lo, hi in zip(masses, mags, edges[:-1], edges[1:]):
        n_weight = _kroupa_number_integral(float(lo), float(hi))
        flux_per_unit_coeff += n_weight * 10.0 ** (-0.4 * mag)

    scale = model_mass_msun / imf_mass_norm
    total_flux = scale * flux_per_unit_coeff
    if total_flux <= 0:
        raise RuntimeError(f"Non-positive integrated SPISEA flux in {mag_column}.")
    return float(-2.5 * np.log10(total_flux))


def try_spisea_model_magnitude(
    key: ModelKey,
    model_mass_msun: float,
    filter_name: str,
    iso_dir: Path,
    seed: int,
) -> ModelMagnitude:
    local_spisea = PROJECT_ROOT / "SPISEA"
    if local_spisea.exists() and str(local_spisea) not in sys.path:
        sys.path.insert(0, str(local_spisea))

    try:
        from spisea import atmospheres, evolution, reddening  # type: ignore
        from spisea import synthetic as syn  # type: ignore
    except Exception as exc:
        raise RuntimeError(f"Could not import SPISEA: {exc}") from exc

    iso_dir.mkdir(parents=True, exist_ok=True)
    log_age = math.log10(key.age_myr * 1.0e6)
    logz = math.log10(key.z_over_zsun)
    try:
        # Distance=10 pc and AKs=0 make this an intrinsic absolute magnitude.
        iso = syn.IsochronePhot(
            log_age,
            0.0,
            10.0,
            metallicity=logz,
            evo_model=evolution.MISTv1(),
            atm_func=atmospheres.get_merged_atmosphere,
            red_law=reddening.RedLawNishiyama09(),
            filters=[filter_name],
            mass_sampling=5,
            iso_dir=str(iso_dir),
            recomp=False,
            verbose=False,
        )
        mag_column = "m_" + syn.get_filter_col_name(filter_name)
        m_k_model = integrated_mag_from_isochrone_imf(iso, mag_column, model_mass_msun)
    except Exception as exc:
        raise RuntimeError(
            "SPISEA model generation failed. Check SPISEA_MODELS/CDBS data, Python version, "
            f"and filter string '{filter_name}'. Original error: {exc}"
        ) from exc

    return ModelMagnitude(
        age_myr=key.age_myr,
        z_over_zsun=key.z_over_zsun,
        logz_over_zsun=logz,
        metallicity=Z_SUN * key.z_over_zsun,
        m_k_model=m_k_model,
        model_mass_msun=model_mass_msun,
        method="SPISEA",
        filter_name=filter_name,
        mass_label="initial stellar mass formed",
        note="SPISEA IsochronePhot integrated over a Kroupa-like IMF and normalized to initial formed mass; host O/H proxy used for [M/H].",
    )


def fallback_model_magnitude(key: ModelKey, model_mass_msun: float) -> ModelMagnitude:
    nearest_age = min(FALLBACK_ML_K, key=lambda x: abs(x - key.age_myr))
    ml_k = FALLBACK_ML_K[nearest_age] * (key.z_over_zsun**0.15)
    luminosity = model_mass_msun / ml_k
    m_k_model = M_K_SUN_2MASS - 2.5 * np.log10(luminosity)
    return ModelMagnitude(
        age_myr=key.age_myr,
        z_over_zsun=key.z_over_zsun,
        logz_over_zsun=math.log10(key.z_over_zsun),
        metallicity=Z_SUN * key.z_over_zsun,
        m_k_model=float(m_k_model),
        model_mass_msun=model_mass_msun,
        method="fallback_ML_K",
        filter_name="2MASS_Ks_analytic",
        mass_label="stellar mass from approximate M/L_K",
        note=(
            f"Fallback uses M_K_sun={M_K_SUN_2MASS:.2f}, base M/L_K={FALLBACK_ML_K[nearest_age]:g}, "
            f"and M/L_K scaled by (Z/Zsun)^0.15 at nearest age {nearest_age:g} Myr."
        ),
    )


def model_grid(
    keys: Iterable[ModelKey],
    model_mass_msun: float,
    filter_name: str,
    iso_dir: Path,
    seed: int,
    force_fallback: bool,
) -> tuple[dict[ModelKey, ModelMagnitude], str | None]:
    unique_keys = sorted(set(keys), key=lambda k: (k.age_myr, k.z_over_zsun))
    models: dict[ModelKey, ModelMagnitude] = {}
    spisea_error: str | None = None

    if not force_fallback:
        try:
            for key in unique_keys:
                with contextlib.redirect_stdout(io.StringIO()):
                    models[key] = try_spisea_model_magnitude(key, model_mass_msun, filter_name, iso_dir, seed)
            return models, None
        except RuntimeError as exc:
            spisea_error = str(exc)
            models.clear()

    for key in unique_keys:
        models[key] = fallback_model_magnitude(key, model_mass_msun)
    return models, spisea_error


def make_mass_row(cluster_row: pd.Series, metal_row: pd.Series, model: ModelMagnitude, age_myr: float, a_k: float, scenario: str) -> dict[str, object]:
    m_k_corr = float(cluster_row["M_K_brightest"]) - a_k
    mass = model.model_mass_msun * 10.0 ** (-0.4 * (m_k_corr - model.m_k_model))
    notes = (
        f"{model.note}; metallicity scenario={scenario}; O/H is host-galaxy proxy, not cluster-local; "
        f"{metal_row['notes']}"
    )
    return {
        "galaxy": cluster_row["galaxy"],
        "instrument": cluster_row["instrument"],
        "component_group": cluster_row["component_group"],
        "SFR_Msun_per_yr": cluster_row["SFR_Msun_per_yr"],
        "logLIR_Lsun": cluster_row["logLIR_Lsun"],
        "M_K_brightest": cluster_row["M_K_brightest"],
        "A_K": a_k,
        "age_Myr": age_myr,
        "oxygen_abundance_12logOH": metal_row["oxygen_abundance_12logOH"],
        "logZ_over_Zsun": model.logz_over_zsun,
        "Z_over_Zsun": model.z_over_zsun,
        "Z": model.metallicity,
        "metallicity_quality_flag": metal_row["quality_flag"],
        "metallicity_source": metal_row["source"],
        "M_cluster_Msun": mass,
        "logM_cluster": float(np.log10(mass)),
        "mass_conversion_method": model.method,
        "notes": notes,
    }


def main() -> int:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.metallicity_summary.parent.mkdir(parents=True, exist_ok=True)
    args.sensitivity_output.parent.mkdir(parents=True, exist_ok=True)

    clusters = pd.read_csv(args.cluster_data)
    metallicity_input = pd.read_csv(args.metallicity_data)
    metallicity_summary = adopt_metallicities(metallicity_input)
    summary_output_cols = [
        "component_group",
        "matched_name",
        "oxygen_abundance_12logOH",
        "logZ_over_Zsun",
        "Z_over_Zsun",
        "quality_flag",
        "source",
        "notes",
    ]
    metallicity_summary[summary_output_cols].to_csv(args.metallicity_summary, index=False)

    merged = clusters.merge(metallicity_summary, on="component_group", how="left", validate="many_to_one")
    missing = merged["quality_flag"].isna()
    if missing.any():
        merged.loc[missing, "oxygen_abundance_12logOH"] = SOLAR_OH12
        merged.loc[missing, "logZ_over_Zsun"] = 0.0
        merged.loc[missing, "Z_over_Zsun"] = 1.0
        merged.loc[missing, "Z"] = Z_SUN
        merged.loc[missing, "quality_flag"] = "E"
        merged.loc[missing, "source"] = "missing from metallicity compilation"
        merged.loc[missing, "notes"] = "No metallicity row found; adopted solar fallback."

    filter_name = choose_spisea_filter(args.filter, args.print_filters)

    adopted_keys = [
        ModelKey(float(age), float(z))
        for age in args.ages_myr
        for z in sorted(merged["Z_over_Zsun"].astype(float).unique())
    ]
    sensitivity_z = sorted(set([1.0, *args.systematic_z_grid, *merged["Z_over_Zsun"].astype(float).round(8).tolist()]))
    sensitivity_keys = [ModelKey(float(age), float(z)) for age in args.ages_myr for z in sensitivity_z]
    models, spisea_error = model_grid(
        [*adopted_keys, *sensitivity_keys],
        args.model_mass,
        filter_name,
        args.iso_dir,
        args.seed,
        args.force_fallback,
    )

    if spisea_error:
        print(f"SPISEA unavailable or failed: {spisea_error}", file=sys.stderr)
        print("Falling back to approximate analytic M/L_K conversion.", file=sys.stderr)
    elif args.force_fallback:
        print("Using approximate analytic M/L_K conversion because --force-fallback was set.")
    else:
        print(f"Using SPISEA model magnitudes with filter '{filter_name}'.")

    adopted_rows: list[dict[str, object]] = []
    sensitivity_rows: list[dict[str, object]] = []

    for _, row in merged.iterrows():
        metal_row = row
        for age in args.ages_myr:
            adopted_key = ModelKey(float(age), float(row["Z_over_Zsun"]))
            adopted_rows.append(make_mass_row(row, metal_row, models[adopted_key], float(age), args.a_k, "adopted_host_or_solar"))

            scenarios = {"adopted_host_or_solar": float(row["Z_over_Zsun"]), "solar": 1.0}
            if row["quality_flag"] == "E":
                for z_grid in args.systematic_z_grid:
                    scenarios[f"systematic_Z_{z_grid:g}Zsun"] = float(z_grid)

            for scenario, z_over_zsun in scenarios.items():
                scenario_metal = metal_row.copy()
                scenario_metal["oxygen_abundance_12logOH"] = z_over_zsun_to_oxygen_abundance(z_over_zsun)
                scenario_metal["quality_flag"] = row["quality_flag"] if scenario == "adopted_host_or_solar" else "systematic"
                scenario_metal["source"] = row["source"] if scenario == "adopted_host_or_solar" else "systematic grid"
                scenario_metal["notes"] = row["notes"]
                key = ModelKey(float(age), float(z_over_zsun))
                out = make_mass_row(row, scenario_metal, models[key], float(age), args.a_k, scenario)
                out["metallicity_scenario"] = scenario
                out["matched_name"] = row.get("matched_name", "")
                sensitivity_rows.append(out)

    adopted = pd.DataFrame(adopted_rows)
    sensitivity = pd.DataFrame(sensitivity_rows)
    adopted.to_csv(args.output, index=False)
    sensitivity.to_csv(args.sensitivity_output, index=False)

    print("\nMetallicity summary:")
    with pd.option_context("display.max_rows", 80, "display.width", 140, "display.precision", 3):
        print(metallicity_summary[["component_group", "oxygen_abundance_12logOH", "Z_over_Zsun", "quality_flag"]].to_string(index=False))

    compact = adopted[adopted["age_Myr"].eq(10.0)][
        ["galaxy", "SFR_Msun_per_yr", "M_K_brightest", "oxygen_abundance_12logOH", "metallicity_quality_flag", "logM_cluster", "mass_conversion_method"]
    ]
    print("\nCompact adopted-mass summary at 10 Myr:")
    with pd.option_context("display.max_rows", 80, "display.width", 150, "display.precision", 3):
        print(compact.to_string(index=False))

    print(f"\nWrote {args.output}")
    print(f"Wrote {args.metallicity_summary}")
    print(f"Wrote {args.sensitivity_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
