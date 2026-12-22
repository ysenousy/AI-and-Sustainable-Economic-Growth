# Replication package

**Artificial Intelligence and Sustainable Economic Growth: Evidence from European Industries**

This package reproduces every empirical table and figure, and the numbers reported in the article and its Supplementary Information, starting from the Eurostat files retrieved for the study. It contains the raw data, the code, and the outputs of a complete run.

## Contents

| Folder or file | Contents |
|---|---|
| `data/raw/eurostat/` | Every file retrieved from the Eurostat dissemination API on 12 December 2026 (JSON-stat data, dataflow metadata and documentation pages), unchanged. |
| `data/raw/sbs/` | Structural business statistics (`sbs_sc_ovw`, enterprise counts) retrieved on 16 December 2026, with `manifest.csv`. |
| `data/metadata/raw_manifest.csv` | Request URL, time of retrieval, size, SHA-256 and status of every raw file. |
| `data/metadata/data_version.csv` | Data version v1: SHA-256 of the 112 raw files used and of the three processed panels. Every analysis stage verifies its inputs against this file. |
| `data/metadata/` (other files) | Industry and country crosswalks, data dictionary, Eurostat code lists, panel quality checks, and `panel_provenance.md`, which documents every transformation from raw file to panel. |
| `data/processed/` | The three analysis panels (rebuilt by `build-panel`). |
| `src/` | Python code (see *Code* below). |
| `config/` | Scope, retrieval and panel-construction settings. |
| `results/tables/` | All results tables from a complete run, with every inference variant and deletion result. |
| `results/paper/tables/`, `results/figures/` | The tables and figures of the article, as CSV/LaTeX and PDF/PNG/JPEG (JPEG at 300 dpi). |
| `results/*_manifest.csv` | SHA-256 of the outputs, by stage, with the data version and upstream manifests it was built from. |
| `requirements.txt` | Pinned Python dependencies (numpy, matplotlib and their dependencies). |
| `requirements-validation.txt` | Optional environment for the external validation script. |

## Requirements

- Python 3.12 (results were produced with Python 3.12.10 on Windows 11).
- The packages pinned in `requirements.txt`. No other software is needed; the analysis uses numpy, and matplotlib only for the figures.
- About 150 MB of disk space. No network access is needed to reproduce the results.

## Reproducing the results

From this folder:

```
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt        # on macOS/Linux: .venv/bin/python
```

Then, with `src` on the Python path:

```
# PowerShell
$env:PYTHONPATH = "src"; .venv/Scripts/python -m aise all

# bash
PYTHONPATH=src .venv/bin/python -m aise all
```

`aise all` runs the stages below in order and stops at the first failed check. A complete run takes a few minutes on a standard laptop. Each stage can also be run on its own (`python -m aise <stage>`); `python -m aise --help` lists them.

| Stage | What it does | Main outputs |
|---|---|---|
| `verify` | Checks that every configured request was retrieved and that every raw file is intact (checksum, parsing, geography, years, numeric values, flags). | `data/metadata/collection_summary/verification.csv` |
| `build-panel` | Builds the annual outcome panel, the AI survey panel and the merged panel, with crosswalks, data dictionary and quality checks. The panels are byte-identical to data version v1. | `data/processed/*.csv`, `data/metadata/panel_quality/` |
| `design` | Exposure reliability, identifying variation under each design's fixed effects, effective cluster counts and minimum detectable effects. | `results/tables/design_*.csv` |
| `econometrics` | Primary first-difference models (S1), Holm adjustments, wild cluster restricted bootstrap, joint classification, secondary designs, falsification tests and heterogeneity. | `results/tables/econometrics_*.csv` |
| `decomposition` | LMDI decomposition of the change in direct emissions, decoupling classes, and the split of the emissions coefficient into output and intensity. | `results/tables/decomposition_*.csv` |
| `robustness` | The robustness grid (alternative exposures, samples, periods, weights and fixed effects), leave-one-out analyses, bootstrap diagnostics and precision calculations. | `results/tables/robustness_*.csv` |
| `weighting` | Exploratory diagnostics specified after the primary and robustness results were known: matched weighted versus equal-weight comparisons and emissions per hour worked. | `results/tables/weighting_*.csv` |
| `sbs-frame` | Enterprise counts from structural business statistics for the estimation sample (context only). | `results/tables/sbs_frame_*.csv` |
| `paper-outputs` | Formats the tables and figures of the article from the results tables and checks the main numbers quoted in the text against their source. | `results/paper/`, `results/figures/` |

`python -m aise verify-outputs` checks every results file listed in the six output manifests, and reports any file in `results/paper/tables/` or `results/figures/` that is not listed. The two `sbs_frame_*.csv` files are context only and have no manifest.

`python -m aise article-copies` applies when the package sits inside the article repository. It copies the figures and tables to `01_Manuscript/`, `03_Figures/` and `04_Tables/`, and checks that the tables typed into the LaTeX sources match row by row. With `--check` it changes nothing and only reports differences.

Inference uses 9,999 bootstrap draws with the fixed seed 20261212, so repeated runs give identical results. After a complete run, the only file that changes is `data/metadata/processed_manifest.csv`, which records the time at which the panels were built.

## Where each table and figure comes from

The numbers are those of the article. Table 1, the comparison with earlier studies, is compiled by hand from the literature. It is not an output of this package and is kept with the article.

| In the article | Source table(s) in `results/tables/` |
|---|---|
| Table 2 | Variable definitions, checked against `config/data_collection.toml` |
| Table 3 | `econometrics_descriptives.csv` (model S1) |
| Table 4 | `econometrics_primary_models.csv` |
| Table 5 | `econometrics_secondary_designs.csv`, `econometrics_falsification.csv` |
| Table 6 | `robustness_grid.csv` (S1, R11a, R11b) |
| Figure 1 | Schematic of the accounting framework, drawn by `src/paper_outputs/build.py`; no data |
| Figure 2 | `econometrics_model_samples.csv` (model S1) and `data/processed/eu_ai_economic_panel.csv`; plotted medians in `results/paper/figure_2_data.csv` |
| Figure 3 | `decomposition_lmdi_aggregates.csv` |
| Figure 4 | `robustness_grid.csv` |
| Supplementary Table A1 | `robustness_grid.csv` |
| Supplementary Table A2 | `econometrics_heterogeneity.csv` |
| Supplementary Table A3 | `weighting_weight_comparisons.csv` |
| Supplementary Table A4 | `weighting_emissions_per_hour.csv`, `weighting_band_thresholds.csv` |
| Numbers quoted in the text | `results/paper/text_number_checks.csv` lists the main numbers that are not in a table, with their source table, row and value |

## Code

| Package | Role |
|---|---|
| `src/aise/` | Configuration, input verification against the data version, and the command line. |
| `src/data_collection/` | Eurostat API access, JSON-stat parsing and raw-file verification. `python -m aise collect` downloads the files again into a new retrieval folder; this is not needed for replication. |
| `src/data_preparation/` | Industry crosswalk, chain-linking of real value added, outcome and AI panels, merge and quality checks. |
| `src/design/` | Design diagnostics and the fixed-effects projections used throughout. |
| `src/econometrics/` | Estimation (OLS with absorbed fixed effects; CR1, HC1 and two-way variances), wild cluster bootstrap, Holm adjustment, claim rules and the stage runner. |
| `src/decomposition/` | LMDI decomposition and joint outcome classification. |
| `src/robustness/` | Robustness specifications, grid, leave-one-out analyses and precision diagnostics. |
| `src/weighting/` | Post-results weighting diagnostics and the enterprise-frame counts. |
| `src/paper_outputs/` | Tables and figures of the article, and the check of the copies in the article's folders. |

### Optional external validation

`src/econometrics/external_validation.py` compares the estimator with established implementations: coefficients and CR1, HC1 and two-way standard errors with statsmodels; wild cluster bootstrap p-values with wildboottest; Holm adjustments and t and F tail probabilities with statsmodels and scipy. It needs the extra packages in `requirements-validation.txt`, installed in a separate environment:

```
python -I src/econometrics/external_validation.py --real
```

It writes `results/tables/econometrics_validation_external.csv`. The Petersen (2009) benchmark check runs only if the public test data file is placed at `data/benchmarks/petersen/test_data.txt`.

## Data sources

All data are public aggregates published by Eurostat:

| Dataset | Content |
|---|---|
| `isoc_eb_ain2` | Enterprises using artificial intelligence technologies (ICT usage in enterprises survey) |
| `nama_10_a64` | National accounts aggregates by industry: gross value added in current prices, previous-year prices and chain-linked volumes |
| `nama_10_a64_e` | National accounts employment by industry: persons and hours worked |
| `env_ac_ainah_r2` | Air emissions accounts by NACE Rev. 2 activity, including total greenhouse gases |
| `env_ac_aeint_r2` | Air emissions intensities (retrieved for reference; not used in the estimates) |
| `sbs_sc_ovw` | Structural business statistics: number of enterprises by size class |

Source: Eurostat. The data are reused in accordance with Eurostat's copyright notice and re-use policy. Eurostat revises its series and is moving its industry tables from NACE Rev. 2 to NACE Rev. 2.1, so a fresh download can return different values; exact replication uses the archived files in `data/raw/`.

## Licence and citation

[To be completed by the authors before deposit: licence for the code and for the derived data, and the persistent identifier (DOI) of the deposited package.]
