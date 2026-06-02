#!/usr/bin/env python
"""Plot SFR--brightest-cluster mass relations with metallicity flags."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / "outputs" / ".matplotlib"))

import matplotlib.pyplot as plt


DEFAULT_MASS_TABLE = PROJECT_ROOT / "outputs" / "randriamanakoto2013_cluster_masses_with_metallicity.csv"
DEFAULT_SENSITIVITY_TABLE = PROJECT_ROOT / "outputs" / "mass_sensitivity_to_age_and_z.csv"
DEFAULT_METALLICITY_SUMMARY = PROJECT_ROOT / "outputs" / "metallicity_adopted_summary.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"
MARKERS = {"VLT/NACO": "o", "Gemini/NIRI": "s"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Make SFR--Mcluster plots and fits.")
    parser.add_argument("--mass-table", type=Path, default=DEFAULT_MASS_TABLE)
    parser.add_argument("--sensitivity-table", type=Path, default=DEFAULT_SENSITIVITY_TABLE)
    parser.add_argument("--metallicity-summary", type=Path, default=DEFAULT_METALLICITY_SUMMARY)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--annotate-n", type=int, default=5)
    return parser.parse_args()


def fit_one(group: pd.DataFrame) -> dict[str, float]:
    x = np.log10(group["SFR_Msun_per_yr"].to_numpy(dtype=float))
    y = group["logM_cluster"].to_numpy(dtype=float)
    if len(group) < 3 or np.unique(x).size < 2:
        return {"intercept_a": np.nan, "slope_b": np.nan, "rms_scatter_dex": np.nan, "pearson_r": np.nan, "spearman_rho": np.nan, "spearman_p": np.nan}

    slope, intercept = np.polyfit(x, y, 1)
    residual = y - (intercept + slope * x)
    rms = float(np.sqrt(np.mean(residual**2)))
    pearson_r = float(np.corrcoef(x, y)[0, 1])
    spearman_rho = np.nan
    spearman_p = np.nan
    try:
        from scipy.stats import spearmanr

        spearman_rho, spearman_p = spearmanr(x, y)
    except Exception:
        pass
    return {
        "intercept_a": float(intercept),
        "slope_b": float(slope),
        "rms_scatter_dex": rms,
        "pearson_r": pearson_r,
        "spearman_rho": float(spearman_rho),
        "spearman_p": float(spearman_p),
    }


def fit_by_age_and_subset(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    subsets = {
        "all": df,
        "quality_BC": df[df["metallicity_quality_flag"].isin(["B", "C"])],
        "solar_fallback_E": df[df["metallicity_quality_flag"].eq("E")],
    }
    for age in sorted(df["age_Myr"].unique()):
        for subset_name, subset_df in subsets.items():
            group = subset_df[subset_df["age_Myr"].eq(age)]
            fit = fit_one(group)
            rows.append({"age_Myr": age, "subset": subset_name, "n": len(group), **fit})
    return pd.DataFrame(rows)


def scatter_by_instrument_and_quality(ax, df: pd.DataFrame, x_col: str, y_col: str, color, label_prefix: str, log_values: bool = False) -> None:
    for instrument, inst_df in df.groupby("instrument"):
        for quality_group, q_df in inst_df.assign(_quality=np.where(inst_df["metallicity_quality_flag"].eq("E"), "E solar fallback", "host O/H proxy")).groupby("_quality"):
            is_fallback = quality_group.startswith("E")
            ax.scatter(
                q_df[x_col],
                q_df[y_col],
                marker=MARKERS.get(instrument, "o"),
                s=42,
                facecolors="none" if is_fallback else color,
                edgecolors=color if is_fallback else "black",
                linewidth=1.0 if is_fallback else 0.45,
                alpha=0.78,
                label=f"{label_prefix}, {instrument}, {quality_group}",
            )


def annotate_extremes(ax, df: pd.DataFrame, x_col: str, y_col: str, n: int) -> None:
    if n <= 0 or df.empty:
        return
    top_sfr = df.nlargest(n, "SFR_Msun_per_yr")
    top_mass = df.nlargest(n, "M_cluster_Msun")
    labels = pd.concat([top_sfr, top_mass]).drop_duplicates("galaxy")
    for _, row in labels.iterrows():
        ax.annotate(row["galaxy"], (row[x_col], row[y_col]), xytext=(4, 4), textcoords="offset points", fontsize=7, alpha=0.85)


def plot_sfr_vs_mcluster(df: pd.DataFrame, output_dir: Path, dpi: int, annotate_n: int) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 5.4))
    ages = sorted(df["age_Myr"].unique())
    colors = plt.cm.viridis(np.linspace(0.10, 0.88, len(ages)))
    for color, age in zip(colors, ages):
        age_df = df[df["age_Myr"].eq(age)]
        scatter_by_instrument_and_quality(ax, age_df, "SFR_Msun_per_yr", "M_cluster_Msun", color, f"{age:g} Myr")
    ref_age = 10.0 if 10.0 in ages else ages[0]
    annotate_extremes(ax, df[df["age_Myr"].eq(ref_age)], "SFR_Msun_per_yr", "M_cluster_Msun", annotate_n)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Galaxy SFR (Msun yr$^{-1}$)")
    ax.set_ylabel("Brightest-cluster stellar mass (Msun)")
    ax.grid(True, which="both", alpha=0.22)
    ax.legend(fontsize=6.3, ncols=2, frameon=False)
    fig.tight_layout()
    fig.savefig(output_dir / "sfr_vs_mcluster_age_grid.png", dpi=dpi)
    plt.close(fig)


def plot_logsfr_vs_logmcluster(df: pd.DataFrame, fits: pd.DataFrame, output_dir: Path, dpi: int, annotate_n: int) -> None:
    fig, ax = plt.subplots(figsize=(7.4, 5.3))
    plot_df = df.copy()
    plot_df["logSFR"] = np.log10(plot_df["SFR_Msun_per_yr"])
    ages = sorted(plot_df["age_Myr"].unique())
    colors = plt.cm.plasma(np.linspace(0.10, 0.86, len(ages)))
    for color, age in zip(colors, ages):
        age_df = plot_df[plot_df["age_Myr"].eq(age)]
        scatter_by_instrument_and_quality(ax, age_df, "logSFR", "logM_cluster", color, f"{age:g} Myr")
        fit = fits[(fits["age_Myr"].eq(age)) & (fits["subset"].eq("all"))].iloc[0]
        x_line = np.linspace(age_df["logSFR"].min(), age_df["logSFR"].max(), 100)
        if np.isfinite(fit["slope_b"]):
            y_line = fit["intercept_a"] + fit["slope_b"] * x_line
            ax.plot(x_line, y_line, color=color, linewidth=1.2, label=f"{age:g} Myr fit")
    ref_age = 10.0 if 10.0 in ages else ages[0]
    annotate_extremes(ax, plot_df[plot_df["age_Myr"].eq(ref_age)], "logSFR", "logM_cluster", annotate_n)
    ax.set_xlabel("log10 SFR (Msun yr$^{-1}$)")
    ax.set_ylabel("log10 brightest-cluster stellar mass (Msun)")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=6.3, ncols=2, frameon=False)
    fig.tight_layout()
    fig.savefig(output_dir / "logsfr_vs_logmcluster_age_grid.png", dpi=dpi)
    plt.close(fig)


def plot_mk_vs_sfr(df: pd.DataFrame, output_dir: Path, dpi: int, annotate_n: int) -> None:
    base = df[df["age_Myr"].eq(sorted(df["age_Myr"].unique())[0])].copy()
    fig, ax = plt.subplots(figsize=(6.8, 5.0))
    for instrument, inst_df in base.groupby("instrument"):
        ax.scatter(inst_df["SFR_Msun_per_yr"], inst_df["M_K_brightest"], marker=MARKERS.get(instrument, "o"), s=48, edgecolor="black", linewidth=0.5, alpha=0.82, label=instrument)
    annotate_extremes(ax, base, "SFR_Msun_per_yr", "M_K_brightest", annotate_n)
    ax.set_xscale("log")
    ax.invert_yaxis()
    ax.set_xlabel("Galaxy SFR (Msun yr$^{-1}$)")
    ax.set_ylabel("Brightest-cluster absolute $K_s$ magnitude")
    ax.grid(True, which="both", alpha=0.22)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_dir / "mk_vs_sfr.png", dpi=dpi)
    plt.close(fig)


def plot_metallicity_distribution(summary: pd.DataFrame, output_dir: Path, dpi: int) -> None:
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    for flag, group in summary.groupby("quality_flag"):
        ax.hist(group["Z_over_Zsun"], bins=np.array([0.3, 0.5, 0.75, 1.0, 1.3, 1.6, 2.1]), histtype="stepfilled", alpha=0.55, label=f"quality {flag}")
    ax.axvline(1.0, color="black", linestyle="--", linewidth=1.0, label="solar")
    ax.set_xlabel("Adopted host proxy Z/Zsun")
    ax.set_ylabel("Number of component groups")
    ax.grid(True, alpha=0.2)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_dir / "metallicity_distribution.png", dpi=dpi)
    plt.close(fig)


def plot_host_vs_solar(sensitivity: pd.DataFrame, output_dir: Path, dpi: int) -> None:
    host = sensitivity[sensitivity["metallicity_scenario"].eq("adopted_host_or_solar")]
    solar = sensitivity[sensitivity["metallicity_scenario"].eq("solar")]
    merged = host.merge(
        solar,
        on=["galaxy", "age_Myr"],
        suffixes=("_host", "_solar"),
    )
    usable = merged[merged["metallicity_quality_flag_host"].isin(["A", "B", "C"])]
    if usable.empty:
        return
    fig, ax = plt.subplots(figsize=(5.6, 5.3))
    sc = ax.scatter(
        usable["logM_cluster_solar"],
        usable["logM_cluster_host"],
        c=usable["Z_over_Zsun_host"],
        cmap="magma",
        s=42,
        edgecolor="black",
        linewidth=0.4,
        alpha=0.85,
    )
    lo = min(usable["logM_cluster_solar"].min(), usable["logM_cluster_host"].min())
    hi = max(usable["logM_cluster_solar"].max(), usable["logM_cluster_host"].max())
    ax.plot([lo, hi], [lo, hi], color="black", linestyle="--", linewidth=1.0)
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("Host proxy Z/Zsun")
    ax.set_xlabel("log10 Mcluster using solar Z")
    ax.set_ylabel("log10 Mcluster using host O/H proxy")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "mcluster_host_vs_solar_metallicity.png", dpi=dpi)
    plt.close(fig)


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    masses = pd.read_csv(args.mass_table)
    sensitivity = pd.read_csv(args.sensitivity_table)
    metallicity = pd.read_csv(args.metallicity_summary)

    fits = fit_by_age_and_subset(masses)
    fits.to_csv(args.output_dir / "logmcluster_logsfr_fit_results.csv", index=False)

    plot_sfr_vs_mcluster(masses, args.output_dir, args.dpi, args.annotate_n)
    plot_logsfr_vs_logmcluster(masses, fits, args.output_dir, args.dpi, args.annotate_n)
    plot_mk_vs_sfr(masses, args.output_dir, args.dpi, args.annotate_n)
    plot_metallicity_distribution(metallicity, args.output_dir, args.dpi)
    plot_host_vs_solar(sensitivity, args.output_dir, args.dpi)

    print("\nFits for log10(M_cluster) = a + b * log10(SFR):")
    with pd.option_context("display.width", 140, "display.precision", 3):
        print(fits.to_string(index=False))
    print(f"\nWrote plots and fit table to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
