"""Keep the copies in the article's folders identical to the package's outputs (`python -m aise article-copies`).

`paper-outputs` is the only place where the figures and Tables 2-6 and A1-A4 are produced. This module copies them to the
folders of the article repository, or with --check changes nothing and reports every difference:

- results/figures/Figure_1 ... Figure_4        ->  03_Figures/ (PDF, PNG and JPEG) and 01_Manuscript/ (PDF)
- results/paper/tables/Table_2 ... Table_A4.csv ->  04_Tables/

The tables typed into manuscript.tex and supplementary_information.tex are never rewritten. Both modes check that each row
of the generated LaTeX tables appears there verbatim and in order. Table 1, the literature comparison, is compiled by hand
and is not an output of the package.
"""

from __future__ import annotations

from pathlib import Path

from .build import OUT_FIGURES, OUT_TABLES

FIGURES = tuple(f"Figure_{n}" for n in range(1, 5))
MAIN_TABLES = tuple(str(n) for n in range(2, 7))
SUPPLEMENTARY_TABLES = tuple(f"A{n}" for n in range(1, 5))
MANUSCRIPT = Path("01_Manuscript/manuscript.tex")
SUPPLEMENT = Path("02_Supplementary_Information/supplementary_information.tex")


class ArticleError(Exception):
    pass


def copies() -> list[tuple[Path, Path]]:
    """(file in the package, copy in the article repository)"""
    pairs = []
    for name in FIGURES:
        pairs += [(OUT_FIGURES / f"{name}.pdf", Path("01_Manuscript") / f"{name}.pdf"),
                  (OUT_FIGURES / f"{name}.pdf", Path("03_Figures") / f"{name}.pdf"),
                  (OUT_FIGURES / f"{name}.png", Path("03_Figures") / f"{name}.png"),
                  (OUT_FIGURES / f"{name}.jpeg", Path("03_Figures") / f"{name}.jpeg")]
    return pairs + [(OUT_TABLES / f"Table_{key}.csv", Path("04_Tables") / f"Table_{key}.csv")
                    for key in MAIN_TABLES + SUPPLEMENTARY_TABLES]


def same(package_file: Path, copy: Path) -> bool:
    """Identical bytes; for CSV files a difference in line endings alone is accepted, because Git may convert them."""
    if not copy.is_file():
        return False
    a, b = package_file.read_bytes(), copy.read_bytes()
    return a == b or (copy.suffix == ".csv" and a == b.replace(b"\r\n", b"\n"))


def typed_table_problems(root: Path, article: Path) -> list[str]:
    """Rows of the generated LaTeX tables that the documents do not contain verbatim and in the same order."""
    problems = []
    for document, keys in ((MANUSCRIPT, MAIN_TABLES), (SUPPLEMENT, SUPPLEMENTARY_TABLES)):
        lines = [line.strip() for line in (article / document).read_text(encoding="utf-8").splitlines()]
        for key in keys:
            rows = [r for r in (root / OUT_TABLES / f"Table_{key}.tex").read_text(encoding="utf-8").splitlines() if "&" in r]
            position = -1
            for row in rows:
                try:
                    position = lines.index(row, position + 1)
                except ValueError:
                    problems.append(f"{document.as_posix()}: a row of Table {key} differs from the package: {row}")
                    break
    return problems


def run_article_copies(root: Path, check_only: bool) -> dict:
    article = root.parent
    if not (article / MANUSCRIPT).is_file() or not (article / SUPPLEMENT).is_file():
        raise ArticleError("the package is not inside the article repository, so there are no copies to compare")
    written, problems = [], []
    for source, copy in copies():
        if same(root / source, article / copy):
            continue
        if check_only:
            problems.append(f"{copy.as_posix()} differs from {source.as_posix()}")
        else:
            (article / copy).write_bytes((root / source).read_bytes())
            written.append(copy.as_posix())
    return {"n_copies": len(copies()), "written": written, "problems": problems + typed_table_problems(root, article)}
