# Randriamanakoto Brightest-Cluster Masses With Host Metallicity Proxies

This project converts brightest star-cluster absolute `K_s` magnitudes from Randriamanakoto et al. 2013, ApJ Letters, 775, L38 into estimated stellar masses, then plots the galaxy-wide SFR against the inferred mass of the brightest detected cluster.

It also attaches host-galaxy gas-phase metallicity proxies where available. The primary metallicity compilation is based on the SUNBIRD K-band cluster luminosity-function paper, Randriamanakoto et al. 2022, MNRAS 513, 4232, Table 2. Those values are host/global or spectroscopic-aperture oxygen abundances calibrated to a common O3N2 base following Kewley & Ellison (2008). They are not cluster-local metallicities.

## Files

- `data/randriamanakoto2013_brightest_clusters.csv`: brightest-cluster `M_K_s`, galaxy `L_IR`, and SFR data.
- `data/sunbird_host_metallicity_compilation.csv`: host oxygen-abundance compilation and quality flags.
- `src/metallicity_utils.py`: conversions from `12+log(O/H)` to `log10(Z/Zsun)`, `Z/Zsun`, and absolute `Z`.
- `src/convert_mk_to_mass.py`: mass conversion using SPISEA when available, otherwise analytic `M/L_K`.
- `src/plot_sfr_mcluster.py`: plots and log-log fits.
- `outputs/`: generated tables and figures.

## Install

```bash
python -m pip install -r requirements.txt
```

The working local setup used here is:

```bash
uv venv .venv --python 3.11
uv pip install -p .venv/bin/python -r requirements.txt
```

SPISEA is used from the local `SPISEA/` checkout via `PYTHONPATH`. Full SPISEA modelling also requires the model data archives described in `SPISEA/docs/getting_started.rst`. In this workspace they were installed under `models/`:

```bash
curl -L -C - -o models/spisea_cdbs.tar.gz https://w.astro.berkeley.edu/~jlu/spisea/spisea_cdbs.tar.gz
tar -xzf models/spisea_cdbs.tar.gz -C models
curl -L -C - -o models/spisea_models.tar.gz https://w.astro.berkeley.edu/~jlu/spisea/spisea_models.tar.gz
tar -xzf models/spisea_models.tar.gz -C models
```

## Run

```bash
MPLCONFIGDIR=outputs/.matplotlib \
PYTHONPATH=SPISEA \
PYSYN_CDBS=models/cdbs \
SPISEA_MODELS=models \
.venv/bin/python src/convert_mk_to_mass.py --print-filters

MPLCONFIGDIR=outputs/.matplotlib \
.venv/bin/python src/plot_sfr_mcluster.py
```

Useful options:

```bash
python src/convert_mk_to_mass.py --a-k 0.2
python src/convert_mk_to_mass.py --ages-myr 5 10 30 100
python src/convert_mk_to_mass.py --filter 2mass,Ks
python src/convert_mk_to_mass.py --force-fallback
```

Main outputs:

- `outputs/randriamanakoto2013_cluster_masses_with_metallicity.csv`
- `outputs/metallicity_adopted_summary.csv`
- `outputs/mass_sensitivity_to_age_and_z.csv`
- `outputs/sfr_vs_mcluster_age_grid.png`
- `outputs/logsfr_vs_logmcluster_age_grid.png`
- `outputs/mk_vs_sfr.png`
- `outputs/metallicity_distribution.png`
- `outputs/mcluster_host_vs_solar_metallicity.png`
- `outputs/logmcluster_logsfr_fit_results.csv`

## Method

The default assumed cluster ages are 5, 10, 30, and 100 Myr. Each brightest cluster is treated as a simple stellar population with a Kroupa-like IMF, no internal K-band extinction correction by default, and solar-scaled abundances.

For finite quality `A`, `B`, or `C` metallicity entries, the host oxygen abundance is converted as:

```text
log10(Z/Zsun) = (12 + log(O/H)) - 8.69
Z = 0.014 * 10**[(12 + log(O/H)) - 8.69]
```

Missing or unusable metallicities are assigned solar metallicity, `12+log(O/H)=8.69`, and quality flag `E`. The sensitivity table also evaluates `Z/Zsun = 0.5, 1.0, 2.0` for solar-fallback systems.

The preferred conversion generates a SPISEA `IsochronePhot` model at distance `10 pc`, the chosen age and metallicity, and a `K_s`-like filter. The code then deterministically integrates the isochrone flux over a Kroupa-like IMF and normalizes it to an initial model mass of `1e6 Msun`. The observed mass scaling is:

```text
M_K_corr = M_K_brightest - A_K
M_cluster = M_model * 10**[-0.4 * (M_K_corr - M_K_model)]
```

When SPISEA is used, the result is labeled as initial stellar mass formed because the SSP luminosity is normalized to initial formed mass.

If SPISEA fails, the fallback is:

```text
L_K/L_Ksun = 10**[-0.4 * (M_K_corr - 3.27)]
M_cluster = ML_K(age, Z) * L_K
ML_K(age, Z) = ML_K(age) * (Z/Zsun)**0.15
```

with rough base `M/L_K` values of 0.01, 0.03, 0.08, and 0.25 at 5, 10, 30, and 100 Myr. Fallback results are marked approximate.

## Quality Flags

- `A`: cluster-local HII-region or cluster spectroscopy metallicity.
- `B`: host-galaxy gas-phase O/H from SUNBIRD/Randriamanakoto+2022 Table 2; usable proxy.
- `C`: probable alias or uncertain match; use only after name verification.
- `D`: inferred from mass-metallicity relation or FMR.
- `E`: assumed solar fallback because no reliable O/H value is available.

## Caveats

- Randriamanakoto et al. 2013 provide `K_s`-band brightest-cluster magnitudes, not cluster masses.
- Individual cluster ages, extinctions, and metallicities are not available from the single-band data.
- Host-galaxy gas-phase O/H is only a proxy for young cluster metallicity.
- The SUNBIRD oxygen abundances are host/global or spectroscopic-aperture values, not cluster-local values.
- O/H is converted to total SSP metallicity assuming solar abundance ratios, which is approximate.
- K-band luminosity in young clusters is extremely age-sensitive, especially around the red-supergiant phase.
- Internal extinction in LIRGs can still matter even in K band.
- Some brightest clusters may be cluster complexes or blends, especially in the more distant systems.
- Several galaxies have missing O/H and are assigned solar metallicity by default.
- The robust result should be presented as a family of mass estimates over age and metallicity, not as one definitive mass per cluster.
- Strong-line metallicity calibrations have systematic offsets; do not mix Rupke et al. values with SUNBIRD/O3N2 values unless a calibration homogenization step is added.
- The SFR is galaxy-wide, while `M_cluster` refers only to the brightest detected cluster.

## Optional Literature Hook

Rupke, Veilleux & Baker 2008, ApJ 674, 172 measured nuclear or near-nuclear oxygen abundances for 100 star-forming LIRGs/ULIRGs. Use this only as a secondary source for missing targets and only after documenting the strong-line calibration used. If added, store those values in `data/external_metallicity_literature.csv` and do not silently mix them with the SUNBIRD Table 2 O3N2-based values.
