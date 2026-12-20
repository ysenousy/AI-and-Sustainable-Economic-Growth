# Artificial Intelligence and Sustainable Economic Growth: Evidence from European Industries

**Yasmine Elgazzar**¹ and **Youssef Senousy**²\*

¹ Department of Economics, Canadian International College (CIC), Cairo, Egypt<br>
² Department of Software Engineering, Faculty of Computers and Information, Sadat Academy for Management Sciences, Cairo, Egypt<br>
\* Corresponding author: youssef.senousy@sadatacademy.edu.eg

This repository contains the manuscript, the Supplementary Information, and the data and code needed to reproduce its empirical tables, figures and numbers.

## Abstract

Artificial intelligence (AI) is expected to raise productivity, but such gains can coincide with falling labour input or rising emissions. Whether the combination sought by Sustainable Development Goals 8 and 13 accompanies AI diffusion has rarely been examined on common data. This study relates changes in the share of enterprises using AI to growth in real value added per hour, total hours and absolute direct greenhouse gas emissions for 302 country–industry units in the 27 EU member states in 2023–2024, controlling for country and industry effects. An accounting framework defines the range of output growth compatible with sustained labour input and lower emissions, and a joint test combines a pre-specified non-inferiority margin for hours with directional conditions for productivity and emissions; growth in total value added is not a separate requirement. A ten-percentage-point larger rise in adoption is associated with growth differentials of 2.50 log points in value added per hour (95% interval −0.75 to 5.75), −0.75 in hours (−2.98 to 1.48) and −3.45 in direct emissions (−8.62 to 1.72). All three intervals include zero, a shortfall in hours growth beyond the 0.50-point margin cannot be excluded, and the joint criterion remains unresolved. Supplementary hours weights narrow the intervals, which exclude zero for productivity and emissions, but hours remain inconclusive and no coefficient demonstrably differs from its unweighted counterpart. Observed emissions fell by 38.88 million tonnes, more than accounted for by utilities and waste and measured without reference to adoption. The estimates are conditional associations and exclude indirect emissions.

**Keywords:** artificial intelligence; labour productivity; working hours; greenhouse gas emissions; absolute decoupling; European industries

**JEL classification:** O33, J23, Q54, Q56

## Research design

The study asks whether European industries in which AI diffused faster also recorded higher growth in real gross value added (GVA) per hour, total hours preserved within a pre-specified tolerance and lower growth in absolute direct greenhouse gas (GHG) emissions. For country $c$, industry $j$ and outcome $Y$, the primary specification is

```math
100\,\Delta \ln Y_{cj} = \alpha_c + \gamma_j + \beta_Y \left(\Delta \mathit{AI}_{cj} / 10\right) + u_{cj}
```

where $\Delta \mathit{AI}_{cj}$ is the 2023–2024 change, in percentage points, in the share of enterprises with at least ten persons employed that use at least one AI technology.

- **Sample.** 302 country–industry units, covering 27 EU member states and 12 industry groups.
- **Inference.** Standard errors are clustered by country (CR1) and accompanied by a null-imposed wild cluster bootstrap with 9,999 draws. Holm adjustment is applied across the three primary outcomes.
- **Accounting framework.** With productivity growth *p*, output growth *g* and growth in emissions intensity *i*, a tolerated hours loss *δ* and falling direct emissions are compatible only if *p* − *δ* ≤ *g* < −*i*. The range can be empty, and a non-empty range is arithmetic compatibility, not statistical evidence.
- **Joint criterion.** An intersection–union test requires the associations with productivity growth to exceed zero, with hours growth to exceed a pre-specified non-inferiority margin of −0.50 log points, and with emissions growth to lie below zero. Each component must pass both its confidence bound and a one-sided bootstrap test at 2.5%. Growth in total GVA is not a separate requirement.
- **Emissions accounting.** A logarithmic mean Divisia index (LMDI) decomposition separates the observed change in tonnes into output and intensity contributions.

The estimates describe conditional associations. The design contains no source of exogenous variation in adoption and does not identify causal effects.

## Principal estimates

Slopes are in log points per ten-percentage-point larger increase in AI adoption, 2023–2024.

| Outcome | Slope | Standard error | 95% interval | Holm-adjusted *p* (CR1 / bootstrap) |
|---|---:|---:|:---:|:---:|
| Real GVA per hour | 2.50 | 1.58 | [−0.75, 5.75] | 0.376 / 0.361 |
| Total hours worked | −0.75 | 1.09 | [−2.98, 1.48] | 0.496 / 0.551 |
| Direct GHG emissions | −3.45 | 2.51 | [−8.62, 1.72] | 0.376 / 0.361 |

All three intervals include zero. Non-inferiority of labour input is not established, and the joint criterion is unresolved: the data do not establish it, and they do not show that any of its conditions fails.

The full set of outcomes is given in [Table 4](04_Tables/Table_4.csv), and the sensitivity analyses in [Table 6](04_Tables/Table_6.csv) and [Supplementary Table A1](04_Tables/Table_A1.csv). [Table 1](04_Tables/Table_1.csv) compares the study with the closest related work.

## Repository structure

| Folder | Contents |
|---|---|
| [`01_Manuscript/`](01_Manuscript/) | LaTeX source of the article, with its bibliography, class and style files, and figures |
| [`02_Supplementary_Information/`](02_Supplementary_Information/) | Harmonisation and sample construction, inference and accounting details, Supplementary Tables A1–A4, and the reproduction protocol |
| [`03_Figures/`](03_Figures/) | Figures 1–4 in PDF and PNG format |
| [`04_Tables/`](04_Tables/) | Tables 1–6 and Supplementary Tables A1–A4 in CSV format |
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

The package uses the article's numbering. It produces Tables 2–6, Supplementary Tables A1–A4 and Figures 1–4; [Table 1](04_Tables/Table_1.csv), the comparison with earlier studies, is compiled by hand. The files in `03_Figures/`, the figures in `01_Manuscript/` and the other tables in `04_Tables/` are copies of the package's outputs. After a change in the package, `python -m aise article-copies` updates them, and `python -m aise article-copies --check` confirms that they are identical and that the tables typed into the LaTeX sources match row by row.

The checksums depend on the exact bytes of the archived files. `.gitattributes` therefore stops Git from converting line endings in `05_Replication_Package/`.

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
