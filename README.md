# Submission package: *Discover Sustainability*

**Artificial Intelligence and Sustainable Economic Growth: Evidence from European Industries**

| Folder | Contents | Upload as |
|---|---|---|
| `01_Manuscript/` | `manuscript.tex` (Springer Nature LaTeX template, `sn-jnl.cls` v3.1), `references.bib`, the class and bibliography style files, and the four figures it includes. | Manuscript (LaTeX source with figures and `.bib`) |
| `02_Supplementary_Information/` | `supplementary_information.tex`: harmonisation and sample construction, inference and accounting details, Supplementary Tables A1–A4, and the reproduction protocol. | Supplementary Information (compile to PDF) |
| `03_Figures/` | Figures 1–4 as vector PDF and 360 dpi PNG. | Figure files |
| `04_Tables/` | Tables 1–5 and A1–A4 as CSV (the same tables are typeset in the LaTeX files). | Not required; for checking |
| `05_Replication_Package/` | Raw Eurostat data, code, processed panels and all results; see its `README.md`. | Deposit in a public repository and cite its DOI |

## Compiling

The manuscript uses pdfLaTeX and BibTeX:

```
cd 01_Manuscript
pdflatex manuscript
bibtex manuscript
pdflatex manuscript
pdflatex manuscript
```

The Supplementary Information uses the standard `article` class:

```
cd 02_Supplementary_Information
pdflatex supplementary_information
pdflatex supplementary_information
```

Both can also be compiled on Overleaf (upload the folder contents and set the compiler to pdfLaTeX). Compile both once and check the layout of the tables and figures before submission.

The reference style is the template's default numbered style (`sn-mathphys-num`). To use another Springer Nature style, change only the class option in the first line of `manuscript.tex` (for example `sn-basic` or `sn-mathphys-ay`) and copy the matching `.bst` file from the template.

## To complete before submission

1. **Authors and affiliations** are filled in, in `manuscript.tex` and on the title page of `supplementary_information.tex`; confirm the names, author order, affiliations and e-mails (corresponding author: Youssef Senousy).
2. **Declarations** in `manuscript.tex`: Funding, Competing interests and Author contributions are marked `[To be completed by the authors.]`. Ethics approval and Consent for publication are given as "Not applicable" because the study uses only published aggregate statistics; confirm this.
3. **Data and code availability**: deposit `05_Replication_Package/` in a public repository (for example Zenodo, figshare or the Harvard Dataverse), then replace the bracketed placeholders in the Data availability and Code availability statements with the repository name and DOI. Choose a licence for the code and derived data and add it to the package `README.md`.
4. **Journal requirements**: check the current *Discover Sustainability* submission guidelines for abstract length (the abstract has 231 words), declaration headings, reference style, figure formats and the article processing charge, and adjust if needed.
5. **Optional acknowledgements**: a commented-out `\bmhead{Acknowledgements}` is in the back matter.
