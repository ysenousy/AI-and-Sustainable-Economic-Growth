# Artificial Intelligence and Sustainable Economic Growth: Evidence from European Industries

**Yasmine Elgazzar**¹ and **Youssef Senousy**²\*

¹ Department of Economics, Canadian International College (CIC), Cairo, Egypt<br>
² Department of Software Engineering, Faculty of Computers and Information, Sadat Academy for Management Sciences, Cairo, Egypt<br>
\* Corresponding author: youssef.senousy@sadatacademy.edu.eg

This repository contains the manuscript, the Supplementary Information, and the data and code needed to reproduce every table, figure and number reported in the study.

## Abstract

Artificial intelligence (AI) is widely expected to raise productivity, but whether its diffusion is compatible with preserved employment and falling emissions, the combination sought by Sustainable Development Goals 8 and 13, has rarely been examined on common data. Eurostat enterprise survey data are matched to national accounts and air emissions accounts for 302 country–industry units across all 27 EU member states. Changes in outcomes between 2023 and 2024 are related to changes in the share of enterprises using AI, controlling for country and industry effects. A ten-percentage-point larger rise in adoption is associated with growth differentials of 2.50 log points in real value added per hour (95% interval −0.75 to 5.75), −0.75 in total hours (−2.98 to 1.48) and −3.45 in absolute direct greenhouse gas emissions (−8.62 to 1.72). All three intervals include zero, and an hours decline larger than the pre-specified 0.50-point margin cannot be excluded. The joint association therefore remains unresolved. Weighting by prior hours tightens the productivity and emissions intervals, but matched comparisons do not establish differences between estimators. Over the same year, covered emissions fell by 38.88 million tonnes, a decline concentrated in utilities and waste and measured without reference to adoption. The criterion permits a small hours decline and imposes no separate condition on growth in total real value added. Simultaneous measurement, uncertain survey precision and the exclusion of indirect emissions limit causal and environmental interpretation.

**Keywords:** artificial intelligence; labour productivity; working hours; greenhouse gas emissions; absolute decoupling; European industries

**JEL classification:** O33, J23, Q54, Q56

## Research design

The study asks whether European industries in which AI diffused faster also recorded higher real gross value added (GVA) per hour, broadly preserved total hours and lower absolute direct greenhouse gas (GHG) emissions. For country $c$, industry $j$ and outcome $Y$, the primary specification is

```math
100\,\Delta \ln Y_{cj} = \alpha_c + \gamma_j + \beta_Y \left(\Delta \mathit{AI}_{cj} / 10\right) + u_{cj}
```

where $\Delta \mathit{AI}_{cj}$ is the 2023–2024 change, in percentage points, in the share of enterprises with at least ten persons employed that use at least one AI technology.

- **Sample.** 302 country–industry units, covering 27 EU member states and 12 industry groups.
- **Inference.** Standard errors are clustered by country (CR1) and accompanied by a null-imposed wild cluster bootstrap with 9,999 draws. Holm adjustment is applied across the three primary outcomes.
- **Joint criterion.** An intersection–union test requires productivity growth above zero, hours growth above a pre-specified non-inferiority margin of −0.50 log points, and emissions growth below zero.
- **Emissions accounting.** A logarithmic mean Divisia index (LMDI) decomposition separates the observed change in tonnes into output and intensity contributions.

The estimates describe conditional associations. The design contains no source of exogenous variation in adoption and does not identify causal effects.

## Principal estimates

Slopes are in log points per ten-percentage-point larger increase in AI adoption, 2023–2024.

| Outcome | Slope | Standard error | 95% interval | Holm-adjusted *p* (CR1 / bootstrap) |
|---|---:|---:|:---:|:---:|
| Real GVA per hour | 2.50 | 1.58 | [−0.75, 5.75] | 0.376 / 0.361 |
| Total hours worked | −0.75 | 1.09 | [−2.98, 1.48] | 0.496 / 0.551 |
| Direct GHG emissions | −3.45 | 2.51 | [−8.62, 1.72] | 0.376 / 0.361 |

The full set of outcomes is given in [Table 3](04_Tables/Table_3.csv), and the sensitivity analyses in [Table 5](04_Tables/Table_5.csv) and [Supplementary Table A1](04_Tables/Table_A1.csv).

## Repository structure

| Folder | Contents |
|---|---|
| [`01_Manuscript/`](01_Manuscript/) | LaTeX source of the article, with its bibliography, class and style files, and figures |
| [`02_Supplementary_Information/`](02_Supplementary_Information/) | Harmonisation and sample construction, inference and accounting details, Supplementary Tables A1–A4, and the reproduction protocol |
| [`03_Figures/`](03_Figures/) | Figures 1–4 in PDF and PNG format |
| [`04_Tables/`](04_Tables/) | Tables 1–5 and Supplementary Tables A1–A4 in CSV format |
| [`05_Replication_Package/`](05_Replication_Package/) | Archived raw data, processed panels, source code and complete results |

## Data

All data are public aggregates published by Eurostat; no confidential microdata are used.

| Dataset | Content | Retrieved |
|---|---|---|
| `isoc_eb_ain2` | Enterprise use of AI technologies | 12 December 2026 |
| `nama_10_a64` | Gross value added by industry | 12 December 2026 |
| `nama_10_a64_e` | Employment and hours worked by industry | 12 December 2026 |
| `env_ac_ainah_r2` | Air emissions accounts by industry | 12 December 2026 |
| `sbs_sc_ovw` | Enterprise counts by size class (frame check only) | 16 December 2026 |

The retrieved files are archived unchanged, with request records and SHA-256 checksums. Because Eurostat revises its series and is moving from NACE Rev. 2 to Rev. 2.1, a fresh download may return different values; exact replication relies on the archived files.

## Reproducing the results

The analysis requires Python 3.12 and the pinned dependencies in `requirements.txt`. The package occupies about 150 MB, and no network access is needed once the dependencies are installed.

**Windows (PowerShell)**

```powershell
cd 05_Replication_Package
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
$env:PYTHONPATH = "src"; .venv/Scripts/python -m aise all
```

**macOS or Linux (bash)**

```bash
cd 05_Replication_Package
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
PYTHONPATH=src .venv/bin/python -m aise all
```

The command verifies the raw files, rebuilds the panels, estimates all models and regenerates the tables and figures, stopping at the first failed check. The bootstrap uses a fixed seed, so repeated runs give identical results. The [replication package documentation](05_Replication_Package/README.md) describes each stage and maps every table and figure to its source file.

## Compiling the documents

The article is compiled with pdfLaTeX and BibTeX:

```
cd 01_Manuscript
pdflatex manuscript
bibtex manuscript
pdflatex manuscript
pdflatex manuscript
```

The Supplementary Information requires pdfLaTeX only. From the repository root:

```
cd 02_Supplementary_Information
pdflatex supplementary_information
pdflatex supplementary_information
```

## Citation

Elgazzar, Y., & Senousy, Y. (2026). *Artificial intelligence and sustainable economic growth: Evidence from European industries* [Unpublished manuscript].

```bibtex
@unpublished{elgazzar2026ai,
  author = {Elgazzar, Yasmine and Senousy, Youssef},
  title  = {Artificial Intelligence and Sustainable Economic Growth: Evidence from European Industries},
  year   = {2026},
  note   = {Unpublished manuscript}
}
```

Use of the underlying data should also acknowledge Eurostat as the source.

## Licence

No licence has yet been assigned to the code and derived data. The Eurostat data are reused in accordance with Eurostat's copyright notice and re-use policy.
