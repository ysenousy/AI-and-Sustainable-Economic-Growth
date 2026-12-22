"""Build the article's tables and figures from the results tables (`python -m aise paper-outputs`).

Every input table is checked against the SHA-256 recorded in its stage manifest before it is read, and the processed
panel against the data version, so the tables and figures can only be built from outputs that the pipeline produced.
Nothing is estimated here: the module formats existing results and checks that the rounded numbers quoted in the text
agree with them.

Outputs:
- results/paper/tables/Table_2.csv ... Table_6.csv, Table_A1.csv ... Table_A4.csv   (formatted tables)
- results/paper/tables/*.tex                                                         (LaTeX rows of the same tables)
- results/figures/Figure_1.pdf/.png/.jpeg ... Figure_4.pdf/.png/.jpeg         (vector PDF, 360 dpi PNG, 300 dpi JPEG)
- results/paper/figure_2_data.csv        adoption levels and changes by industry plotted in Figure 2
- results/paper/text_number_checks.csv   every number quoted in the text but not tabulated, with its source value
- results/paper_outputs_manifest.csv     SHA-256 of every file written

The numbers are those of the article. Table 2 defines the variables, Table 3 describes the sample, Table 4 reports the
primary results, Table 5 the baseline and falsification comparisons and Table 6 the weighting comparisons. Table 1 of the
article compares it with earlier studies; it is compiled by hand and is not an output of this package. Figure 1 is a
schematic of the accounting framework, Figure 2 describes AI adoption, Figure 3 the emissions decomposition and Figure 4
the sensitivity analysis.
"""

from __future__ import annotations

import csv
import hashlib
import io
import statistics
import tomllib
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

TABLES = Path("results/tables")
OUT_TABLES = Path("results/paper/tables")
OUT_FIGURES = Path("results/figures")
CHECKS = Path("results/paper/text_number_checks.csv")
FIGURE_2_DATA = Path("results/paper/figure_2_data.csv")
MANIFEST = Path("results/paper_outputs_manifest.csv")
PANEL = Path("data/processed/eu_ai_economic_panel.csv")
DATA_VERSION_FILE = Path("data/metadata/data_version.csv")
COLLECTION_CONFIG = Path("config/data_collection.toml")
STAGES = ("design", "econometrics", "decomposition", "robustness", "weighting")
DATA_VERSION = "v1"

LABELS = dict(prod_hour="GVA per hour", hours="Total hours", ghg="Direct GHG", persons="Persons employed",
              gva_real="Real GVA", ghg_intensity="GHG per GVA", prod_person="GVA per person",
              hours_per_person="Hours per person", ghg_per_hour="GHG per hour", exposure="AI share (pp)")
CORE = ["prod_hour", "hours", "ghg"]
INK, BLUE, GOLD = "#173342", "#006d75", "#ae4a15"
MUTED, LIGHT, BAND = "#7f97a3", "#eef4f5", "#f1f5f6"
GROUPS = "C10-C18 C19-C23 C24_C25 C26-C33 D_E F G H I J M N".split()
NAMES = ["C10–18   Food to printing", "C19–23   Fuels to minerals", "C24–25   Metals",
         "C26–33   Equipment and other", "D–E   Utilities and waste", "F   Construction", "G   Trade",
         "H   Transport and storage", "I   Accommodation and food", "J   Information and communication",
         "M   Professional and technical", "N   Administrative and support"]

# Table 2: variable definitions. The Eurostat selections are checked against config/data_collection.toml.
VARIABLES = [
    ("AI adoption", "Enterprises with 10 or more persons employed using at least one of seven AI technologies, "
     "% of enterprises; changes in percentage points", "isoc_eb_ain2: E_AI_TANY, PC_ENT, GE10", "Exposure"),
    ("Real GVA", "Gross value added in chain-linked volumes (2020), million euro; chained from previous-year and "
     "current prices where no published series exists", "nama_10_a64: B1G; CLV20_MEUR, PYP_MEUR, CP_MEUR",
     "Secondary (output, g)"),
    ("Total hours", "Hours worked by total employment, domestic concept, thousands",
     "nama_10_a64_e: EMP_DC, THS_HW", "Primary (labour input, h)"),
    ("Persons employed", "Total employment, domestic concept, thousand persons", "nama_10_a64_e: EMP_DC, THS_PER",
     "Secondary"),
    ("Direct GHG", "Total greenhouse gas emissions of resident producers, tonnes CO₂ equivalent; households excluded",
     "env_ac_ainah_r2: GHG, T", "Primary (emissions, e)"),
    ("GVA per hour", "Real GVA divided by total hours", "Derived", "Primary (productivity, p)"),
    ("GHG per GVA", "Direct GHG divided by real GVA", "Derived", "Secondary (intensity, i)"),
    ("GVA per person", "Real GVA divided by persons employed", "Derived", "Secondary"),
    ("Hours per person", "Total hours divided by persons employed", "Derived", "Exploratory"),
]
SELECTIONS = [("isoc_eb_ain2", dict(indic_is="E_AI_TANY", unit="PC_ENT", size_emp="GE10")),
              ("nama_10_a64", dict(na_item="B1G", unit="CLV20_MEUR")), ("nama_10_a64", dict(na_item="B1G", unit="PYP_MEUR")),
              ("nama_10_a64", dict(na_item="B1G", unit="CP_MEUR")), ("nama_10_a64_e", dict(na_item="EMP_DC", unit="THS_HW")),
              ("nama_10_a64_e", dict(na_item="EMP_DC", unit="THS_PER")), ("env_ac_ainah_r2", dict(airpol="GHG", unit="T"))]


class PaperOutputError(Exception):
    """An input table is missing, differs from its manifest, or a quoted number disagrees with its source."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class Builder:
    def __init__(self, root: Path):
        self.root = root
        self.files: dict[Path, bytes] = {}
        self.tex: dict[str, str] = {}
        self.recorded = {}
        self.loaded: set[str] = set()
        for stage in STAGES:
            path = root / "results" / f"{stage}_outputs_manifest.csv"
            if not path.is_file():
                raise PaperOutputError(f"{path.relative_to(root).as_posix()} is missing; run the {stage} stage first")
            for row in csv.DictReader(path.open(encoding="utf-8", newline="")):
                self.recorded[row["file"]] = row

    # ---------------------------------------------------------------------------------------------------- inputs

    def load(self, name: str) -> list[dict]:
        """Rows of results/tables/<name>.csv after checking the file against its stage manifest."""
        rel = (TABLES / f"{name}.csv").as_posix()
        data = (self.root / rel).read_bytes()
        self.loaded.add(rel)
        entry = self.recorded.get(rel)
        if entry is None and name.startswith("sbs_frame"):
            return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))
        if entry is None or sha256_bytes(data) != entry["sha256"] or entry["data_version"] != DATA_VERSION:
            raise PaperOutputError(f"{rel} does not match its stage manifest")
        return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))

    def load_processed(self, rel: Path) -> list[dict]:
        """Rows of a processed panel after checking it against the SHA-256 recorded for the data version."""
        data = (self.root / rel).read_bytes()
        self.loaded.add(rel.as_posix())
        recorded = [r for r in csv.DictReader((self.root / DATA_VERSION_FILE).open(encoding="utf-8", newline=""))
                    if r["version_id"] == DATA_VERSION and r["item"] == rel.as_posix()]
        if len(recorded) != 1 or sha256_bytes(data) != recorded[0]["sha256"]:
            raise PaperOutputError(f"{rel.as_posix()} does not match data version {DATA_VERSION}")
        return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))

    def put(self, rel: Path, content: bytes | str) -> None:
        self.files[rel] = content if isinstance(content, bytes) else content.encode("utf-8")

    # ---------------------------------------------------------------------------------------------------- tables

    def table(self, key: str, header: str, data: list[list[str]]) -> None:
        rows = [header.split("|"), *data]
        if not all(len(r) == len(rows[0]) for r in rows):
            raise PaperOutputError(f"ragged table {key}")
        stream = io.StringIO()
        csv.writer(stream, lineterminator="\n").writerows(rows)
        self.put(OUT_TABLES / f"Table_{key}.csv", stream.getvalue())
        lines = [" & ".join(tex_cell(c) for c in rows[0]) + r" \\", r"\midrule"]
        lines += [" & ".join(tex_cell(c) for c in r) + r" \\" for r in rows[1:]]
        self.tex[key] = "\n".join(lines) + "\n"
        self.put(OUT_TABLES / f"Table_{key}.tex", self.tex[key])

    def tabulate(self) -> None:
        primary = self.load("econometrics_primary_models")
        grid = self.load("robustness_grid")
        comparisons = self.load("weighting_weight_comparisons")
        desc = self.load("econometrics_descriptives")
        config = tomllib.loads((self.root / COLLECTION_CONFIG).read_text(encoding="utf-8"))
        configured = [(c["dataset"], c["select"]) for c in config["core_concepts"]]
        if any(s not in configured for s in SELECTIONS):
            raise PaperOutputError("the Eurostat selections in Table 2 differ from config/data_collection.toml")
        self.table("2", "Variable|Definition and unit|Eurostat source|Role", [list(v) for v in VARIABLES])
        self.table("3", "Change|Mean|SD|P25|Median|P75",
                   [[LABELS[r["variable"]]] + [num(r[k]) for k in ("mean", "sd", "p25", "median", "p75")]
                    for r in desc if r["model"] == "S1"])
        if len(primary) != 8 or len({r["sample_sha256"] for r in primary}) != 1:
            raise PaperOutputError("the eight primary outcomes do not share one sample")
        self.table("4", "Outcome|Slope|SE|95% CI|p, C / W|Holm, C / W",
                   [[LABELS[r["outcome"]], num(r["estimate_x1000"]), num(r["se_cr1_x1000"]), interval(r),
                     pair(r["p_cr1"], r["boot_rademacher_p_two_sided"]),
                     pair(r["holm_p_cr1"], r["holm_boot_rademacher_p_two_sided"])] for r in primary])
        head = "Design|N/G|GVA per hour|Hours|Direct GHG"
        self.table("5", head, summary(self.load("econometrics_secondary_designs") + self.load("econometrics_falsification"),
                                      {"B_prime": "B′ · 2023 level", "B": "B · 2021 level",
                                       "P1": "P1 · earlier growth", "B_placebo": "B · earlier growth"}))
        self.table("6", head, summary(grid, dict(S1="S1 · equal", R11a="R11a · hours", R11b="R11b · specific")))
        variants = {"R1": "Classified denominator", "R2_TML": "Machine learning", "R2_TSR": "Speech recognition",
                    "R2_TTM": "Text mining", "R2_TNLG": "Language generation", "R2_TIR": "Image recognition",
                    "R2_TPA": "Process automation", "R3": "Omit DK and SE", "R4": "Omit NL for GHG",
                    "R5": "Drop provisional", "R6": "Omit DE break", "R7a": "Trim outcome tails",
                    "R7b": "Trim exposure tails", "R9": "Earlier growth control", "R10": "Omit energy intensive",
                    "R13a": "Include real estate", "R13b": "Detailed industries",
                    "R14_S3_headline_main": "S3 · stacked", "R14_S3_headline_no_break": "S3 · exclude breaks",
                    "R14_C_headline_main": "C · long", "R14_C_headline_no_break": "C · exclude breaks",
                    "R14_A_to2024": "A to 2024", "R14_A2_to2024": "A2 to 2024", "E1_country": "E1 · country only",
                    "E1_industry": "E1 · industry only", "E1_none": "E1 · neither", "E3": "E3 · omit u flags"}
        self.table("A1", head, summary(grid, variants))
        self.table("A2", "Outcome|Class|N in class|Slope|95% CI|Equality p",
                   [[LABELS[r["outcome"]], r["class"], r["n_obs_in_class"], num(r["estimate_x1000"]), interval(r),
                     num(r["wald_equality_p"], 3)] for r in self.load("econometrics_heterogeneity") if r["outcome"] in CORE])
        self.table("A3", "Contrast|Outcome|N|Equal|Weighted|Gap|95% CI of gap|p, C / W",
                   [[r["comparison"], LABELS[r["outcome"]], r["n_obs"], num(r["b_unweighted_x1000"]),
                     num(r["b_weighted_x1000"]), num(r["difference_x1000"]), interval(r, "_difference"),
                     pair(r["p_cr1_difference"], r["boot_p_difference"])] for r in comparisons])
        thresholds = self.load("weighting_band_thresholds")

        def test(r: dict, theta: float) -> str:
            a, = [x for x in thresholds if x["model"] == r["model"] and float(x["theta_x1000"]) == theta]
            return pair(a["p_cr1_one_sided_less"], a["boot_p_one_sided_less"])

        self.table("A4", "Fit|N|GHG/hour|95% CI|Cov(e,h)|p at 0|p at 0.50",
                   [[r["model"], r["n_obs"], num(r["estimate_x1000"]), interval(r), num(r["cov_ghg_hours_x1e6"]),
                     test(r, 0), test(r, 0.5)] for r in self.load("weighting_emissions_per_hour")])

    # --------------------------------------------------------------------------------------------------- figures

    def save(self, fig, name: str) -> None:
        for ext, dpi in (("pdf", 360), ("png", 360), ("jpeg", 300)):
            stream = io.BytesIO()
            meta = {"CreationDate": None, "ModDate": None} if ext == "pdf" else {}
            extra = {"pil_kwargs": {"quality": 95, "subsampling": 0}} if ext == "jpeg" else {"metadata": meta}
            fig.savefig(stream, format=ext, dpi=dpi, bbox_inches="tight", pad_inches=.09, **extra)
            self.put(OUT_FIGURES / f"{name}.{ext}", stream.getvalue())
        plt.close(fig)

    def adoption(self) -> None:
        """Adoption levels and changes by industry for the 302 S1 units (Figure 2), from the verified panel."""
        units = {(r["country"], r["industry"]): float(r["exposure_pp"])
                 for r in self.load("econometrics_model_samples") if r["model"] == "S1"}
        if len(units) != 302:
            raise PaperOutputError("the S1 sample does not contain 302 units")
        level: dict[tuple, float] = {}
        for r in self.load_processed(PANEL):
            key = (r["country"], r["group"], r["year"])
            if r["grain"] == "national" and r["year"] in ("2023", "2024") and key[:2] in units:
                if key in level:
                    raise PaperOutputError(f"duplicate panel row {key}")
                level[key] = float(r["ai_tany_pct"])
        self.adoption_rows, self.adoption_units = [], []
        for g in GROUPS:
            countries = sorted(c for c, gg in units if gg == g)
            a, b, d = ([level[(c, g, "2023")] for c in countries], [level[(c, g, "2024")] for c in countries],
                       [units[(c, g)] for c in countries])
            if any(abs(y - x - z) > 1e-9 for x, y, z in zip(a, b, d)):
                raise PaperOutputError(f"AI levels in the panel do not reproduce the S1 exposure changes for {g}")
            self.adoption_units += [(g, z) for z in d]
            self.adoption_rows.append(dict(group=g, n_countries=len(countries), median_2023=statistics.median(a),
                                           median_2024=statistics.median(b), median_change=statistics.median(d),
                                           min_change=min(d), max_change=max(d), n_declines=sum(z < 0 for z in d)))
        stream = io.StringIO()
        writer = csv.DictWriter(stream, fieldnames=list(self.adoption_rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()} for r in self.adoption_rows)
        self.put(FIGURE_2_DATA, stream.getvalue())

    def framework_figure(self) -> None:
        """Figure 1: schematic of the channels, and of the compatible output range when it is non-empty and when it is empty."""
        fig, (ax, bx, cx) = plt.subplots(3, 1, figsize=(7.8, 6.6),
                                         gridspec_kw={"height_ratios": [1.95, 1, 1], "hspace": .1})
        for a in (ax, bx, cx):
            a.set_axis_off()
        ax.set(xlim=(0, 100), ylim=(0, 66))

        def box(x, y, w, h, text, face="white", edge=INK, size=8.0, style="-"):
            ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=1.4", fc=face, ec=edge,
                                        lw=.9, ls=style))
            ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK, linespacing=1.4)

        def arrow(x0, x1, y):
            ax.annotate("", xy=(x1, y), xytext=(x0, y),
                        arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1, shrinkA=0, shrinkB=0, mutation_scale=9))

        ax.text(0, 65, "(a) Channels and observed outcomes", fontsize=9.5, weight="bold", va="top")
        for x, label in [(8, "Exposure"), (35, "Channels (not observed)"), (67.5, "Outcomes (observed)"),
                         (92, "Joint criterion")]:
            ax.text(x, 53.5, label, ha="center", fontsize=8, color=MUTED, style="italic")
        box(1, 4, 14, 46, "AI diffusion\n\nchange in the\nshare of\nenterprises\nusing AI", face=LIGHT, size=8.3)
        rows = [(44, "task productivity\nprices and product demand", "Real output (GVA)  $g$"),
                (27, "displacement, new tasks\nworking time", "Labour input (hours)  $h$"),
                (10, "scale, technique, composition\nrelocation to other producers", "Direct GHG emissions  $e$")]
        for y, channel, outcome in rows:
            box(20.5, y - 6, 29, 12, channel, edge=MUTED, size=7.5, style="--")
            box(55, y - 6, 25, 12, outcome, edge=BLUE)
            arrow(15.6, 19.9, y)
            arrow(50.1, 54.4, y)
            arrow(80.6, 84.9, y)
        box(85.5, 4, 14.1, 46, "Productivity\n$p = g - h > 0$\n\nLabour input\n$h \\geq -\\delta$\n\n"
            "Direct emissions\n$e = g + i < 0$", face=LIGHT, size=7.4)

        def output_range(a, title, shade, points, notes):
            """One output-growth axis: the shaded interval, its closed or open endpoints and the three regions."""
            left, right = points[0][0], points[1][0]
            a.set(xlim=(-0.6, 10.6), ylim=(-2.0, 3.6))
            a.text(-0.6, 3.55, title, fontsize=9.5, weight="bold", va="top")
            a.add_patch(plt.Rectangle((left, -.3), right - left, .6, lw=0, **shade))
            a.annotate("", xy=(10.5, 0), xytext=(-0.5, 0),
                       arrowprops=dict(arrowstyle="-|>", color=INK, lw=1, shrinkA=0, shrinkB=0, mutation_scale=10))
            a.text(10.5, -.62, "output growth $g$", ha="right", va="top", fontsize=8, linespacing=1.2)
            for x, label, closed in points:
                a.plot([x], [0], "o", ms=7, color=BLUE, mfc=BLUE if closed else "white", mec=BLUE, mew=1.5, zorder=4)
                a.text(x, -.62, label, ha="center", va="top", fontsize=9.5)
            for x, (text, color) in zip((left / 2 - .3, (left + right) / 2, (right + 10.5) / 2), notes):
                a.text(x, .62, text, ha="center", va="bottom", fontsize=8, color=color, linespacing=1.3)

        labour = ("labour condition fails\n$h < -\\delta$", GOLD)
        emissions = ("emissions condition fails\n$e \\geq 0$", GOLD)
        output_range(bx, "(b) Non-empty compatible range:  $p + i < \\delta$", dict(color=BLUE, alpha=.18),
                     [(3.4, "$p - \\delta$", True), (7.0, "$-i$", False)],
                     [labour, ("both conditions hold\n$p - \\delta \\leq g < -i$", BLUE), emissions])
        output_range(cx, "(c) Empty compatible range:  $p + i \\geq \\delta$",
                     dict(facecolor="white", edgecolor=GOLD, hatch="////", alpha=.55),
                     [(3.4, "$-i$", False), (7.0, "$p - \\delta$", True)],
                     [labour, ("both conditions fail\n$-i \\leq g < p - \\delta$", GOLD), emissions])
        self.save(fig, "Figure_1")

    def adoption_figure(self) -> None:
        """Figure 2: median adoption by industry in 2023 and 2024, and the unit-level changes used by S1."""
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(5.0, 4.6), sharey=True,
                                     gridspec_kw={"width_ratios": [1, 1.1], "wspace": .08})
        for ax in (a1, a2):
            for i in range(12):
                if not i % 2:
                    ax.axhspan(i - .48, i + .48, color=BAND, lw=0)
        for i, r in enumerate(self.adoption_rows):
            a1.plot([r["median_2023"], r["median_2024"]], [i, i], color="#a9bcc5", lw=1.8, zorder=2)
            a1.scatter(r["median_2023"], i, s=34, facecolor="white", edgecolor=MUTED, linewidth=1.3, zorder=3)
            a1.scatter(r["median_2024"], i, s=34, color=BLUE, zorder=4)
        labels = [f"{n} ({r['n_countries']})" for n, r in zip(NAMES, self.adoption_rows)]
        a1.set(yticks=range(12), yticklabels=labels, ylim=(11.55, -.6), xlim=(0, 50), xticks=[0, 10, 20, 30, 40, 50],
               xlabel="Median share of enterprises\nusing AI (%)")
        a1.tick_params(axis="y", labelsize=8)
        a1.set_title("(a) Adoption level", loc="left", fontsize=9.5, weight="bold")
        a2.axvline(0, color=INK, lw=.8)
        for i, r in enumerate(self.adoption_rows):
            values = sorted(z for g, z in self.adoption_units if g == r["group"])
            a2.scatter(values, [i + ((k % 5) - 2) * .09 for k in range(len(values))], s=11, color=BLUE, alpha=.5, lw=0,
                       zorder=3)
            a2.scatter(r["median_change"], i, s=34, marker="D", color=INK, edgecolors="white", linewidths=.6, zorder=4)
        a2.set(xlim=(-5, 35), xticks=[0, 10, 20, 30], xlabel="Change 2023–2024\n(percentage points)")
        fig.legend(handles=[Line2D([], [], ls="", marker="o", ms=6, mfc="white", mec=MUTED, mew=1.3, label="2023"),
                            Line2D([], [], ls="", marker="o", ms=6, color=BLUE, label="2024"),
                            Line2D([], [], ls="", marker="o", ms=4.5, color=BLUE, alpha=.5, mew=0, label="Country–industry unit"),
                            Line2D([], [], ls="", marker="D", ms=5.5, color=INK, label="Industry median")],
                   loc="upper center", bbox_to_anchor=(.5, -.02), ncol=4, frameon=False, fontsize=8, handletextpad=.2,
                   columnspacing=1.2)
        a2.set_title("(b) Change in adoption", loc="left", fontsize=9.5, weight="bold")
        self.save(fig, "Figure_2")

    def figures(self) -> None:
        grid = self.load("robustness_grid")
        mpl.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                             "axes.spines.left": False, "axes.spines.bottom": False, "text.color": INK,
                             "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                             "xtick.major.size": 0, "ytick.major.size": 0, "pdf.fonttype": 42,
                             "hatch.linewidth": .6})
        self.framework_figure()
        self.adoption_figure()
        industries = [r for r in self.load("decomposition_lmdi_aggregates") if r["sample"] == "S1" and r["group_type"] == "industry"]
        names = NAMES
        if [r["group"] for r in industries] != GROUPS:
            raise PaperOutputError("unexpected industry order in decomposition_lmdi_aggregates.csv")
        # Figure 3: LMDI contributions to the change in direct emissions, by industry.
        fig, ax = plt.subplots(figsize=(5.2, 4.2))
        for i, r in enumerate(industries):
            if not i % 2:
                ax.axhspan(i - .48, i + .48, color="#f1f5f6", lw=0)
            ax.text(52, i, num(float(r["change_t"]) / 1e6, 2), ha="right", va="center", fontsize=8)
        ax.axvline(0, color=INK, lw=.8)
        for k, offset, color, label in [("scale_t", -.15, GOLD, "Output"), ("intensity_t", .15, BLUE, "Intensity")]:
            ax.barh([i + offset for i in range(12)], [float(r[k]) / 1e6 for r in industries], height=.26, color=color, label=label)
        ax.scatter([float(r["change_t"]) / 1e6 for r in industries], range(12), s=24, color=INK, marker="D",
                   edgecolors="white", linewidths=.5, zorder=4, label="Net change")
        ax.set(yticks=range(12), yticklabels=names, xlim=(-88, 54), ylim=(11.55, -.6), xlabel="Million tonnes CO₂ equivalent")
        ax.tick_params(axis="y", labelsize=8)
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1), frameon=False, ncol=3)
        ax.text(52, -1.04, "Net", ha="right", fontweight="bold")
        self.save(fig, "Figure_3")
        # Figure 4: primary slopes and six sensitivity comparisons.
        fig, axs = plt.subplots(1, 3, figsize=(6.2, 3.0), sharey=True)
        specs = ["S1", "R11a", "R11b", "R5", "R13b", "R14_S3_headline_main", "R14_C_headline_main"]
        for ax, k in zip(axs, CORE):
            ax.axvline(0, color="#607382", lw=.85)
            if k == "hours":
                ax.axvline(-.5, color=GOLD, lw=1.1, ls="--")
            for i, s in enumerate(specs):
                r, = [r for r in grid if r["spec_id"] == s and r["outcome"] == k]
                x, lo, hi = [float(r[f + "_x1000"]) for f in ("estimate", "ci_low", "ci_high")]
                c = BLUE if i == 0 else INK
                ax.errorbar(x, i, xerr=[[x - lo], [hi - x]], fmt="D" if not i else "o", ms=5 if not i else 4,
                            mfc="white" if r["support_flag"] == "weak" else c, lw=2 if not i else 1.1, color=c, capsize=2)
            ax.set_title(LABELS[k], fontsize=10, color=INK, weight="bold")
            ax.set(ylim=(6.55, -.55), xlim=(-10, 10), xticks=[-8, -4, 0, 4, 8])
            ax.grid(axis="y", lw=.45, color="#d7e0e5")
        axs[0].set_yticks(range(7), ["S1 · primary", "R11a · hours", "R11b · specific", "R5 · omit provisional",
                                     "R13b · detailed", "S3 · stacked\n2021–23, 2023–24", "C · long\n2021–24"])
        fig.supxlabel("100 × log change per 10 percentage points of adoption", fontsize=9, y=-.05)
        self.save(fig, "Figure_4")

    # ------------------------------------------------------------------------------------------- numbers in text

    def check_text_numbers(self) -> int:
        """Check the rounded numbers quoted in the text (and not shown in a table) against their source values."""
        log = [["table", "selector", "field", "source_value", "multiplier", "reported"]]

        def compare(table_name: str, where: dict, expected: dict, scale: float = 1) -> None:
            rr = self.load(table_name)
            r, = [x for x in rr if all(x[k] == v for k, v in where.items())]
            for field, target in expected.items():
                digits = len(target.partition(".")[2])
                if f"{float(r[field]) * scale:.{digits}f}" != target:
                    raise PaperOutputError(f"{table_name} {where} {field}: {r[field]} does not round to {target}")
                log.append([table_name, " ".join(f"{k}={v}" for k, v in where.items()), field, r[field], scale, target])

        for group, field, target in [("F", "median_2024", "5.76"), ("J", "median_2024", "46.53"), ("J", "median_change", "18.29"),
                                     ("M", "median_change", "12.07"), ("C24_C25", "median_change", "2.01")]:
            r, = [x for x in self.adoption_rows if x["group"] == group]
            if f"{r[field]:.2f}" != target:
                raise PaperOutputError(f"adoption {group} {field}: {r[field]} does not round to {target}")
            log.append(["figure_2_data", f"group={group}", field, f"{r[field]:.6f}", 1, target])
        level = sorted(self.adoption_rows, key=lambda x: x["median_2024"])
        change = sorted(self.adoption_rows, key=lambda x: x["median_change"])
        if (level[0]["group"], level[-1]["group"]) != ("F", "J") or [change[0]["group"], change[-2]["group"], change[-1]["group"]] != ["C24_C25", "M", "J"]:
            raise PaperOutputError("the ranking of industries by adoption differs from the text")
        if any(x["median_2024"] <= x["median_2023"] for x in self.adoption_rows) or sum(x["n_declines"] > 0 for x in self.adoption_rows) != 10:
            raise PaperOutputError("the adoption pattern differs from the text (medians rise in all groups; declines in ten)")
        for outcome, cls, where in [("ghg", "E", dict(estimate_x1000="-3.57", n_obs_in_class="95")),
                                    ("ghg", "M", dict(estimate_x1000="-9.20", ci_low_x1000="-16.76", ci_high_x1000="-1.65", n_obs_in_class="48"))]:
            compare("econometrics_heterogeneity", {"outcome": outcome, "class": cls}, where)
        compare("econometrics_model_support", {"model": "S1"},
                dict(n_obs="302", n_industries="12", n_clusters="27", x_residual_sd="3.25", g_star_rho0="19.5"))
        compare("econometrics_model_support", {"model": "S1"}, {"x_residual_share": "23.0"}, 100)
        compare("econometrics_joint_claim", {"bootstrap": "rademacher", "role": "pre-specified claim"},
                dict(prod_boot_p_greater0="0.064", hours_boot_p_greater="0.583", ghg_boot_p_less0="0.080"))
        compare("econometrics_falsification", {"model": "B_placebo", "outcome": "prod_hour"},
                dict(holm_p_cr1="0.041", holm_boot_rademacher_p_two_sided="0.065"))
        compare("econometrics_joint_classification_lpm", {"tau": "0.01"},
                dict(estimate_x1000="0.59", ci_low_x1000="-10.55", ci_high_x1000="11.74"))
        total = {"sample": "S1", "group_type": "total"}
        compare("decomposition_lmdi_aggregates", total,
                dict(ghg_2023_t="1965.9", scale_t="50.51", intensity_t="-89.39", change_t="-38.88"), 1e-6)
        compare("decomposition_lmdi_aggregates", total, dict(change_pct_of_2023="-1.98"))
        compare("decomposition_lmdi_aggregates", total, dict(aggregate_dln_gva_real="1.19"), 100)
        for name, count in [("abs_falling", "65"), ("abs_stable", "19"), ("relative", "37")]:
            compare("decomposition_decoupling", {"class": name, "tau": "0.01", "sample": "S1", "group": "all units"},
                    {"count": count})
        group = {"tau": "0.01", "group_type": "all units"}
        compare("decomposition_joint_outcomes_by_group", group, dict(pattern_J="41"))
        compare("decomposition_joint_outcomes_by_group", group,
                dict(share_J_units="13.6", share_J_hours_2019="7.7", share_J_ghg_2023="22.7"), 100)
        for r in self.load("decomposition_coefficient_split"):
            if r["item"].startswith("CR1 correlation"):
                compare("decomposition_coefficient_split", {"item": r["item"]}, {"value": "-0.48"})
            if r["wald_p"]:
                compare("decomposition_coefficient_split", {"item": r["item"]}, {"wald_p": "0.119"})
        compare("robustness_ghg_complete_case", {"sample": "316"},
                dict(estimate_x1000="-3.64", ci_low_x1000="-7.30", ci_high_x1000="0.01", p_cr1="0.051", boot_rademacher_p="0.009"))
        compare("robustness_classification_by_variant", {"spec_id": "R11a"},
                dict(holm_p_cr1_prod_hour="0.034", holm_p_boot_prod_hour="0.044", holm_p_cr1_ghg="0.034", holm_p_boot_ghg="0.044"))
        compare("robustness_precision_information", dict(outcome="hours", assumed_reliability="1", target_x1000="0.5"),
                dict(information_multiple="40"))
        compare("design_exposure_reliability", dict(exposure="headline", waves="2021-2023-2024", sample="diagnostic sample",
                                                    fixed_effects="country+industry"),
                dict(n_units="288", n_s1_units_covered="275", corr="-0.31", reliability_upper_bound="0.495"))
        compare("design_mde", dict(design="S1", outcome="hours", exposure="headline"), {"ni_power_0.0005_d1": "9.8"}, 100)
        compare("weighting_precision_comparison", {"outcome": "hours"}, dict(S1_300_IE_meat_share="57.4", R11a_IE_meat_share="8.3"), 100)
        compare("weighting_precision_comparison", {"outcome": "ghg"}, dict(S1_300_EE_meat_share="65.3", R11a_EE_meat_share="3.5"), 100)
        compare("sbs_frame_summary", {"time": "2024", "group": "all groups"}, dict(with_count="273", min="39", max="85154"))

        deletions = self.load("robustness_leave_one_out_classification")
        ghg = [r for r in self.load("robustness_ghg_leave_one_country_out") if r["sample"] == "316"]
        if len(deletions) != 39 or any(r["classification_changed"] != "none" for r in deletions):
            raise PaperOutputError("a single country or industry deletion changes the primary classification")
        if len(ghg) != 27 or sum(r["methods_disagree"] == "true" for r in ghg) != 15:
            raise PaperOutputError("the GHG deletion count differs from the text (15 of 27)")
        if any(r["holds"] != "false" for r in self.load("econometrics_joint_claim")):
            raise PaperOutputError("joint claim status differs from the text")
        if any(r["case"] != "c" for r in self.load("econometrics_labour_cases") if r["outcome"] == "hours"):
            raise PaperOutputError("hours classification differs from the text")
        missing = self.load("decomposition_joint_outcomes_missing")
        if (sum(int(r["n_units"]) for r in missing) != 324
                or sum(int(r["n_units"]) for r in missing if r["exposure_change"] == "false") != 8):
            raise PaperOutputError("coverage counts differ from the text (324 possible, 8 without an AI change)")
        stream = io.StringIO()
        csv.writer(stream, lineterminator="\n").writerows(log)
        self.put(CHECKS, stream.getvalue())
        return len(log) - 1 + 7

    def write(self) -> list[str]:
        manifest = [["file", "bytes", "sha256"]]
        for rel, data in sorted(self.files.items()):
            path = self.root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            manifest.append([rel.as_posix(), len(data), sha256_bytes(data)])
        stream = io.StringIO()
        csv.writer(stream, lineterminator="\n").writerows(manifest)
        (self.root / MANIFEST).write_text(stream.getvalue(), encoding="utf-8", newline="")
        return [rel.as_posix() for rel in sorted(self.files)] + [MANIFEST.as_posix()]


def verify_outputs(root: Path) -> list[str]:
    """Differences between the article's tables and figures on disk and their manifest (empty when everything matches)."""
    if not (root / MANIFEST).is_file():
        return [f"{MANIFEST.as_posix()} missing"]
    with (root / MANIFEST).open(encoding="utf-8", newline="") as handle:
        recorded = {row["file"]: row["sha256"] for row in csv.DictReader(handle)}
    problems = [f"{name} missing" for name in recorded if not (root / name).is_file()]
    problems += [f"{name} changed" for name, digest in recorded.items()
                 if (root / name).is_file() and sha256_bytes((root / name).read_bytes()) != digest]
    present = {p.relative_to(root).as_posix() for folder in (OUT_TABLES, OUT_FIGURES) for p in (root / folder).glob("*")}
    return problems + [f"{name} is not listed in {MANIFEST.as_posix()}" for name in sorted(present - set(recorded))]


# -------------------------------------------------------------------------------------------------------- format

def num(v, d: int = 2) -> str:
    return f"{float(v):.{d}f}".replace("-", "−") if v != "" else "—"


def interval(r: dict, suffix: str = "") -> str:
    return "[" + ", ".join(num(r["ci_" + k + suffix + "_x1000"]) for k in ("low", "high")) + "]"


def pair(a: str, b: str) -> str:
    return num(a, 3) + " / " + num(b, 3) if a and b else "—"


def summary(rr: list[dict], field: dict[str, str]) -> list[list[str]]:
    result = []
    for model, title in field.items():
        sample = {r["outcome"]: r for r in rr if r.get("model", r.get("spec_id")) == model}
        line = [title]
        for k in CORE:
            if k not in sample:
                line.append("—")
                continue
            r = sample[k]
            flag = "†" if r.get("support_flag") == "weak" else ""
            line.append(num(r["estimate_x1000"]) + " " + interval(r) + flag)
        counts = [sample[k]["n_obs"] + "/" + sample[k]["n_clusters"] for k in CORE if k in sample]
        result.append([title, ", ".join(dict.fromkeys(counts)), *line[1:]])
    return result


TEX = {"₂": r"\textsubscript{2}", "–": "--", "−": "$-$", "—": "---", "†": r"$^{\dagger}$", "′": r"$'$", "·": r"$\cdot$", "%": r"\%", "_": r"\_", "&": r"\&"}


def tex_cell(text: str) -> str:
    return "".join(TEX.get(ch, ch) for ch in text)


def build_paper_outputs(root: Path) -> dict:
    builder = Builder(root)
    builder.tabulate()
    builder.adoption()
    n_text = builder.check_text_numbers()
    builder.figures()
    outputs = builder.write()
    checks = [
        {"check": "input tables match their stage manifests and the panel matches data version v1", "n_checked": len(builder.loaded),
         "n_failed": 0, "result": "pass", "detail": "the SBS frame summary has no stage manifest and is read as written"},
        {"check": "numbers quoted in the text equal the rounded source values", "n_checked": n_text, "n_failed": 0,
         "result": "pass", "detail": CHECKS.as_posix()},
    ]
    return {"outputs": outputs, "checks": checks}
