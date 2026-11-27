# Aberration transfer in EUV point-diffraction interferometry

This repository provides numerical data and computational scripts associated with the manuscript **“Pinhole aberration transfer and its physical origins in extreme-ultraviolet point-diffraction interferometry.”**

## Overview

Point-diffraction interferometry (PDI) uses a pinhole-generated reference wave for optical wavefront measurement. This study investigates how incident Zernike aberrations affect the reference wave of an extreme-ultraviolet (EUV) pinhole. Full-vector finite-difference time-domain (FDTD) simulations are used to characterize intrinsic aberrations and first- and second-order aberration transfer, including interactions between different incident modes. Simplified thin-screen, scalar beam-propagation, and semi-vectorial models are used to interpret the observed behavior and evaluate faster prediction of reference-wave errors.

The repository includes processed numerical results supporting the figures and tables, Lumerical scripts describing the FDTD simulation configurations, and Python scripts for extracting and analyzing aberration-transfer coefficients and evaluating the simplified models.

## Numerical data

| File | Contents |
|---|---|
| `data/PDI_Numerical_Data_Curated.xlsx` | Curated data tables organized into intrinsic aberrations, transfer coefficients, predictive validation, physical-model comparisons, and diameter/runtime studies. See the `START_HERE` worksheet for the figure-to-data mapping and units. |
| `data/PDI_Residual_Wavefront_501x501.csv` | Processed 501 × 501 residual reference-wave grid corresponding to Fig. 2(b). |
| `data/fdtd_summaries/` | Far-field Zernike coefficients of every FDTD run (one row per run), extracted from the FDTD output by `summarize_fdtd_runs.py`. These are the inputs of the scripts in `data_processing/`. |

The manuscript's predictive tests use the transfer coefficients extracted at **12 mλ**. In particular, the 50 mλ paired-input predictions use the fixed **T(12)** coefficients rather than a fit performed at 50 mλ.

## Code organization

| Directory | Files | Purpose |
|---|---|---|
| `fdtd_simulations/` | `pinhole_template.fsp` | Lumerical project containing the simulation objects modified by the `.lsf` scripts |
| `fdtd_simulations/` | `single_mode_amplitude_scan.lsf` | Single-mode inputs Z4–Z15 at ±12, ±25, ±50 and ±100 mλ |
| `fdtd_simulations/` | `paired_mode_h12.lsf` | Paired-mode inputs for all 66 mode pairs at 12 mλ |
| `fdtd_simulations/` | `paired_mode_h25_h50.lsf` | Paired-mode inputs at 25 and 50 mλ |
| `fdtd_simulations/` | `diameter_thickness_scan.lsf` | Pinhole diameter scan (d/d_Airy = 0.6–1.2) and film-thickness runs |
| `fdtd_simulations/` | `runtime_benchmark_fdtd.lsf` | FDTD runtime for Table 3 |
| `data_processing/` | `summarize_fdtd_runs.py` | Extract far-field Zernike coefficients from saved FDTD outputs |
| `data_processing/` | `analyze_single_mode.py` | Single-mode first- and second-order transfer and amplitude dependence |
| `data_processing/` | `analyze_paired_mode.py` | Cross-coupling coefficients and paired-mode predictions |
| `data_processing/` | `analyze_diameter_scan.py` | Diameter-dependent FDTD results and model comparisons |
| `physical_models/` | `pinhole_common.py`, `bpm_pade.py`, `thin_screen_h1.py` | Shared geometry, illumination and Zernike fitting; scalar and semi-vectorial BPM; thin-screen model |
| `physical_models/` | `bpm_intrinsic.py`, `bpm_transfer_library.py`, `transfer_coefficients.py` | Model intrinsic aberrations; model runs for coefficient extraction; H(1), H(2), T from a model run library |
| `physical_models/` | `runtime_benchmark_models.py` | Model runtimes for Table 3 |
| `physical_models/` | `bpm_predictions_diameter_thickness.json` | Semi-vectorial BPM predictions for the diameter and thickness scan |

The batch labels `v16`, `v17` and `v20` that appear in the FDTD output file names and in the script comments refer to the single-mode scan, the paired-mode scans and the diameter/thickness scan, respectively. Plotting scripts are not included; the accompanying processed data can be used to reproduce plots independently.

## Simulation parameters and conventions

The baseline system uses a Cr pinhole of diameter **195 nm** in a **150 nm** film, at wavelength **46.8 nm**, numerical aperture **0.25**, and linearly **x-polarized** illumination. Zernike modes follow Noll ordering. Input modes are Z4–Z15; wavefront coefficients are expressed in milliwavelengths (mλ). First-order transfer coefficients are dimensionless, while second-order and cross-coupling coefficients are in (mλ)⁻¹.

The `.lsf` scripts and the model code apply the pupil phase as exp(−i2πW), whereas the manuscript uses exp(+i2πW); input coefficients therefore differ in sign (c_manuscript = −c_script). The analysis scripts convert H(1) to the manuscript convention; H(2) and T are unaffected.

Scripts in `fdtd_simulations/` require Ansys Lumerical FDTD and are run from `pinhole_template.fsp`. The Python scripts use the packages listed in `requirements.txt`; default input and output paths are relative to the repository root, and results are written to `results/`.

## Availability of raw FDTD outputs

The FDTD parameter scans produce a large number of intermediate `.mat` simulation files. **These raw outputs are not included in this repository because of their volume.** The repository provides the Lumerical scripts used to run the simulations, the per-run Zernike summaries extracted from them, and the processed data supporting the manuscript's results. To rerun the analysis from raw electromagnetic output, execute the relevant `.lsf` scripts and process the resulting `.mat` files with `summarize_fdtd_runs.py`.

The repository does not claim to contain every intermediate electromagnetic field or to provide a one-command, end-to-end reproduction of the full FDTD campaign.
