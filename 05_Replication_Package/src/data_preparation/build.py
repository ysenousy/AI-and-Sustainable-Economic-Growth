"""Build the analysis panels and their documentation from the raw files (`aise build-panel`).

Outputs:
- data/processed/outcomes_annual.csv       annual outcome history (country x group x year), both grains
- data/processed/ai_survey_panel.csv       irregular AI survey panel (country x survey group x wave)
- data/processed/eu_ai_economic_panel.csv  merged panel at country x group x year
- data/metadata/industry_crosswalk.csv, country_crosswalk.csv, data_dictionary.csv
- data/metadata/panel_quality/*.csv        validation checks, coverage, attrition, feasibility
- data/metadata/panel_inputs.csv, processed_manifest.csv  raw inputs and processed outputs with SHA-256
"""

from __future__ import annotations

import csv
import hashlib
import tomllib
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from aise.config import ConfigError, ProjectConfig
from data_collection.spec import CollectionSpec

from . import quality
from .ai_panel import build_ai_panel, column
from .crosswalk import DECOMPOSITIONS, OVERLAPPING_AI_GROUPS, UNMATCHED_AI_GROUPS, ai_group_status, leaf_components
from .outcomes import build_outcomes
from .panel import Sample, merge_panel
from .sources import load_sources

PREP_CONFIG = Path("config") / "data_preparation.toml"
ISO_EXCEPTIONS = {"EL": "GR"}  # Eurostat uses EL for Greece


@dataclass
class PrepConfig:
    ref_year: int
    review_threshold: float
    headline: str
    no_ai: str
    techs: list[str]
    new_techs: list[str]
    comparable_waves: list[int]
    grains: dict[str, list[str]]
    grain_descriptions: dict[str, str]
    samples: list[Sample]

    @property
    def indicators(self) -> list[str]:
        return [self.headline, self.no_ai, *self.techs, *self.new_techs]


def load_prep_config(root: Path) -> PrepConfig:
    path = root / PREP_CONFIG
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        grains = {name: list(g["groups"]) for name, g in data["grains"].items()}
        samples = []
        for name, s in data["samples"].items():
            if s["grain"] not in grains:
                raise ConfigError(f"sample {name}: unknown grain {s['grain']}")
            samples.append(Sample(name, s["grain"], frozenset(s.get("exclude_groups", [])), frozenset(s.get("exclude_countries", [])),
                                  s.get("max_outcome_year"), s.get("description", "")))
        return PrepConfig(
            data["panel"]["real_gva_reference_year"], data["panel"]["review_abs_log_change"],
            data["ai"]["headline"], data["ai"]["no_ai"], list(data["ai"]["technologies_all_waves"]), list(data["ai"]["technologies_new"]),
            list(data["ai"]["headline_comparable_waves"]), grains, {n: g.get("description", "") for n, g in data["grains"].items()}, samples,
        )
    except (OSError, KeyError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"Invalid {PREP_CONFIG.as_posix()}: {exc}") from exc


def _fmt(value) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return repr(round(value, 8))
    return str(value)


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        for row in rows:
            writer.writerow({f: _fmt(row.get(f)) for f in fields})
    return path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def industry_crosswalk(ai_labels: dict[str, str], nace_codes: dict[str, list[str]], grains: dict[str, list[str]]) -> list[dict]:
    rows = []
    for code, label in ai_labels.items():
        status = ai_group_status(code, grains)
        leaves = leaf_components(code) if status["target"] else ()
        published = {d: status["target"] in nace_codes.get(d, ()) for d in ("nama_10_a64", "nama_10_a64_e", "env_ac_ainah_r2")}
        rows.append({
            "ai_group": code, "ai_group_label": label, "match": status["match"],
            "target": status["target"], "grains": status["grains"],
            "published_in_nama_10_a64": published["nama_10_a64"] if status["target"] else "",
            "published_in_nama_10_a64_e": published["nama_10_a64_e"] if status["target"] else "",
            "published_in_env_ac_ainah_r2": published["env_ac_ainah_r2"] if status["target"] else "",
            "exact_decomposition": " + ".join(DECOMPOSITIONS[code][0]) if code in DECOMPOSITIONS else "",
            "leaf_codes": " + ".join(leaves),
            "note": status["note"],
        })
    return rows


def country_crosswalk(countries: list[str], geo_labels: dict[str, str]) -> list[dict]:
    return [{"eurostat_geo": c, "iso_3166_alpha2": ISO_EXCEPTIONS.get(c, c), "name": geo_labels.get(c, ""), "in_eu27_scope": True,
             "note": "Eurostat code EL = ISO GR (Greece)" if c in ISO_EXCEPTIONS else ""} for c in countries]


DESCRIPTIONS = {
    "grain": ("Industry grain: national (compulsory survey breakdown) or detailed (finest exact match)", ""),
    "country": ("EU member state, Eurostat geo code (EL = Greece)", ""),
    "group": ("Industry group code (NACE Rev. 2, as used by the ICT enterprise survey)", ""),
    "group_label": ("Industry group label (Eurostat NACE Rev. 2 codelist)", ""),
    "year": ("Calendar year of the outcome", "year"),
    "gva_cp_meur": ("Gross value added (B1G), current prices", "million EUR"),
    "gva_cp_source": ("published, components (exact sum of NACE parts) or missing: reason", ""),
    "gva_cp_codes": ("NACE codes whose values were used (+ = summed)", ""),
    "gva_cp_flags": ("Eurostat status flags of the inputs (p provisional, e estimated, d definition differs, b break...)", ""),
    "gva_pyp_meur": ("Gross value added at previous year's prices (used to chain real GVA)", "million EUR"),
    "gva_pyp_flags": ("Flags of the previous-year-price inputs", ""),
    "gva_real_clv20_meur": ("Real GVA, chain-linked volumes, reference year 2020 (level equals current prices in 2020); not additive across groups", "million EUR, 2020 chain-linked"),
    "gva_real_method": ("published CLV20 (Eurostat) or chained from PYP/CP (annual overlap: sum PYP(t) / sum CP(t-1))", ""),
    "gva_real_flags": ("Flags of the real GVA level. Published CLV20: the cell's own flag. Chained: flags of every input the level depends on (current prices in 2020 and each annual link between 2020 and the year)", ""),
    "persons_ths": ("Total employment, domestic concept (EMP_DC), persons", "thousand persons"),
    "persons_source": ("published, components or missing: reason", ""),
    "persons_codes": ("NACE codes used", ""), "persons_flags": ("Flags of the inputs", ""),
    "hours_ths": ("Hours actually worked, total employment, domestic concept (EMP_DC)", "thousand hours"),
    "hours_source": ("published, components or missing: reason", ""),
    "hours_codes": ("NACE codes used", ""), "hours_flags": ("Flags of the inputs", ""),
    "ghg_t": ("Greenhouse gas emissions (CO2, N2O, CH4, HFC, PFC, SF6, NF3) in CO2 equivalent, air emissions accounts (residence principle, production-based)", "tonnes CO2e"),
    "ghg_source": ("published, components or missing: reason", ""),
    "ghg_codes": ("NACE codes used", ""), "ghg_flags": ("Flags of the inputs (i = imputed by Eurostat, e estimated)", ""),
    "prod_hour_eur": ("Labour productivity: real GVA per hour worked = 1000 x gva_real_clv20_meur / hours_ths; levels are not comparable across countries (no price-level adjustment)", "EUR (2020 chain-linked) per hour"),
    "prod_person_eur": ("Real GVA per person employed = 1000 x gva_real_clv20_meur / persons_ths (alternative productivity measure, reported separately)", "EUR (2020 chain-linked) per person"),
    "ghg_intensity_t_per_meur": ("Emissions intensity = ghg_t / gva_real_clv20_meur", "tonnes CO2e per million EUR (2020 chain-linked)"),
    "change_elapsed_years": ("Elapsed time of every dln_ change: one calendar year (t-1 to t); not annualized multi-year changes", "years"),
    "dln_gva_real": ("Log change of real GVA from t-1 to t (from CLV20 or ln(sum PYP(t)/sum CP(t-1)))", "log points"),
    "dln_gva_real_flags": ("Flags of the inputs to the change", ""),
    "dln_persons": ("Log change of persons employed, t-1 to t", "log points"), "dln_persons_flags": ("Flags of both years", ""),
    "dln_hours": ("Log change of hours worked, t-1 to t", "log points"), "dln_hours_flags": ("Flags of both years", ""),
    "dln_ghg": ("Log change of GHG emissions, t-1 to t", "log points"), "dln_ghg_flags": ("Flags of both years", ""),
    "dln_prod_hour": ("Log change of real GVA per hour = dln_gva_real - dln_hours", "log points"),
    "dln_prod_person": ("Log change of real GVA per person = dln_gva_real - dln_persons", "log points"),
    "dln_ghg_intensity": ("Log change of emissions intensity = dln_ghg - dln_gva_real", "log points"),
    "ai_group": ("ICT enterprise survey industry group code", ""),
    "ai_group_label": ("Survey industry group label (Eurostat)", ""),
    "wave": ("Survey wave (year of fieldwork)", "year"),
    "crosswalk_match": ("exact or no exact match (see industry_crosswalk.csv)", ""),
    "grains": ("Analysis grains that use this survey group", ""),
    "reference_period": ("Reference period of AI use in the survey", ""),
    "release_timing": ("When Eurostat releases the wave", ""),
    "ai_tany_definition": ("Technologies counted by the headline indicator in this wave: documented by Eurostat for 2025, inferred from published codes for 2021-2024", ""),
    "ai_tany_provisionally_comparable": ("true for 2021, 2023, 2024: same published technology codes, so treated as comparable provisionally; questionnaire wording and coverage not verified. false for 2025: the headline counts 8 technologies", ""),
    "ai_unclassified_pp": ("100 - headline share - 'no AI' share: enterprises counted in neither (item non-response or national routing; ESMS isoc_e 15.1)", "percentage points"),
    "ai_tany_among_classified_pct": ("Headline share among enterprises classified as users or non-users = 100 x any / (any + none); sensitivity measure, assumes the unclassified resemble the classified", "% of classified enterprises"),
    "ai_any7_lower_bound_pct": ("Largest single share among the 7 technology indicators published under the same codes in every wave: a lower bound for 'any of the 7' (cross-wave comparability provisional)", "% of enterprises"),
    "ai_tany_change_pp": ("Change of the headline share since the previous wave with a value (not annualized)", "percentage points"),
    "ai_tany_change_from_wave": ("Wave the change is measured from", "year"),
    "ai_tany_change_elapsed_years": ("Years between the two waves", "years"),
    "ai_tany_change_provisionally_comparable": ("true if neither wave is 2025: both headlines use the same published technology codes (comparability provisional, questionnaires not verified)", ""),
    "ai_tany_change_break_free": ("False if the later wave's headline value carries Eurostat's break-in-series flag b (e.g. FR and SE in 2023, some NL groups in 2025)", ""),
    "ai_wave": ("The year is an AI survey wave and AI columns are attached", ""),
    "samples": ("Candidate samples whose universe includes the row (config/data_preparation.toml)", ""),
}


def _column_source(name: str) -> str:
    if name.startswith(("ai_unclassified", "ai_tany_among", "ai_any7", "ai_tany_change", "ai_tany_definition", "ai_tany_provisionally_comparable")):
        return "derived from isoc_eb_ain2"
    if name.startswith("ai_"):
        return "isoc_eb_ain2 (unit PC_ENT, size_emp GE10)"
    if name.startswith(("dln_", "prod_", "ghg_intensity", "change_elapsed")):
        return "derived"
    if name.startswith("gva_real"):
        return "nama_10_a64 B1G (CLV20_MEUR, or chained from PYP_MEUR and CP_MEUR)"
    if name.startswith("gva_cp"):
        return "nama_10_a64 B1G CP_MEUR"
    if name.startswith("gva_pyp"):
        return "nama_10_a64 B1G PYP_MEUR"
    if name.startswith("persons"):
        return "nama_10_a64_e EMP_DC THS_PER"
    if name.startswith("hours"):
        return "nama_10_a64_e EMP_DC THS_HW"
    if name.startswith("ghg"):
        return "env_ac_ainah_r2 GHG T"
    if name in ("group_label", "ai_group_label"):
        return "Eurostat codelist label"
    return "key or classification" if name in ("grain", "country", "group", "year", "wave", "ai_group") else "constructed (see description)"


def data_dictionary(files: dict[str, list[str]], indicator_labels: dict[str, str]) -> list[dict]:
    rows = []
    for file, fields in files.items():
        for name in fields:
            if name in DESCRIPTIONS:
                description, unit = DESCRIPTIONS[name]
            else:
                base, _, part = name.rpartition("_")
                code = next((c for c in indicator_labels if column(c) == base), None)
                label = indicator_labels.get(code, "") if code else ""
                description, unit = {
                    "pct": (f"{code}: {label}", "% of enterprises with 10+ persons employed"),
                    "flag": (f"{code}: Eurostat status flag", ""),
                    "status": (f"{code}: value, suppressed (status only) or not published", ""),
                }.get(part, ("", ""))
            source = _column_source(name)
            rows.append({"file": file, "column": name, "description": description, "unit": unit, "source_or_derivation": source})
    return rows


def build_panel(config: ProjectConfig, spec: CollectionSpec) -> dict[str, object]:
    prep = load_prep_config(config.root)
    years = list(range(config.outcome_history[0], config.outcome_history[1] + 1))
    countries = list(config.countries)
    sources = load_sources(config, spec, prep.indicators)
    cells = sources.cells

    def get_cell(series, geo, code, year):
        return cells.get((series, geo, code, year))

    ai_labels = sources.labels["ai_groups"]
    unknown = sorted({g for groups in prep.grains.values() for g in groups} - set(ai_labels))
    if unknown:
        raise ConfigError(f"Grain groups are not survey industry groups: {unknown}")

    outcomes = build_outcomes(get_cell, prep.grains, countries, years, prep.ref_year)
    ai_rows = build_ai_panel(get_cell, countries, ai_labels, sources.ai_waves, prep.indicators, prep.techs, prep.headline,
                             prep.comparable_waves, prep.grains, no_ai=prep.no_ai)
    panel, merge_report = merge_panel(outcomes, ai_rows, prep.grains, prep.samples)
    group_labels = sources.labels["nace_r2"]
    for row in panel:
        row["group_label"] = group_labels.get(row["group"], "")

    processed = config.paths["data_processed"]
    meta = config.paths["data_metadata"]
    qdir = meta / "panel_quality"
    outputs = {
        "outcomes_annual.csv": write_csv(processed / "outcomes_annual.csv", outcomes),
        "ai_survey_panel.csv": write_csv(processed / "ai_survey_panel.csv", ai_rows),
    }
    panel_fields = ["grain", "country", "group", "group_label", "year", "samples", "ai_wave"] + [
        k for k in dict.fromkeys(k for r in panel for k in r) if k not in ("grain", "country", "group", "group_label", "year", "samples", "ai_wave")]
    outputs["eu_ai_economic_panel.csv"] = write_csv(processed / "eu_ai_economic_panel.csv", panel, panel_fields)

    # Validation, coverage, attrition, feasibility
    headline_col = f"{column(prep.headline)}_pct"
    nace_codes = sorted(set(sources.nace_codes["nama_10_a64"]) | set(sources.nace_codes["env_ac_ainah_r2"]))
    precision = quality.series_precision(cells)
    additivity, additivity_review = quality.additivity_checks(get_cell, countries, years, precision)
    chain, chain_review = quality.chain_link_check(get_cell, countries, nace_codes, years, precision)
    checks = []
    for name, rows, key in (("outcomes_annual", outcomes, ("grain", "country", "group", "year")),
                            ("ai_survey_panel", ai_rows, ("country", "ai_group", "wave")),
                            ("eu_ai_economic_panel", panel, ("grain", "country", "group", "year"))):
        duplicates = len(rows) - len({tuple(r[k] for k in key) for r in rows})
        checks.append({"check": "unique_keys", "scope": f"{name} ({', '.join(key)})", "n_checked": len(rows), "n_outside_tolerance": duplicates,
                       "tolerance": "no duplicate keys", "max_value": None, "detail": "", "result": "pass" if duplicates == 0 else "fail"})
    checks.append({"check": "rows_preserved_in_merge", "scope": "eu_ai_economic_panel vs outcomes_annual", "n_checked": len(outcomes),
                   "n_outside_tolerance": abs(len(panel) - len(outcomes)), "tolerance": "left join keeps every outcome row",
                   "max_value": None, "detail": f"{len(panel)} panel rows", "result": "pass" if len(panel) == len(outcomes) else "fail"})
    for m in merge_report.rows:
        checks.append({"check": "one_to_one_merge", "scope": f"{m['grain']} grain", "n_checked": m["ai_rows_for_grain_groups"],
                       "n_outside_tolerance": m["ai_rows_unmatched"], "tolerance": "every AI row of a grain group matches exactly one outcome row",
                       "max_value": None, "detail": "; ".join(f"{k}={v}" for k, v in m.items() if k != "grain"), "result": "pass"})
    checks += additivity + [chain, quality.ghg_unit_check(get_cell, countries, nace_codes, years)]
    checks += quality.ai_consistency_checks(ai_rows, headline_col, f"{column(prep.no_ai)}_pct",
                                            [f"{column(t)}_pct" for t in prep.techs], [f"{column(t)}_pct" for t in prep.new_techs])
    checks += quality.nonpositive_check(outcomes)
    review = quality.large_changes(outcomes, prep.review_threshold)
    matrix, attrition, structure = quality.feasibility(panel, prep.samples, sources.ai_waves, years, prep.comparable_waves, headline_col)
    variation = quality.ai_within_variation(panel, prep.samples, sources.ai_waves, prep.comparable_waves, headline_col)
    ai_by_unit, ai_by_wave = quality.ai_coverage(ai_rows, [column(i) for i in prep.indicators], prep.grains)

    written = [
        write_csv(qdir / "validation_checks.csv", checks),
        write_csv(qdir / "additivity_review.csv", additivity_review,
                  ["series", "country", "parent", "year", "published", "sum_of_parts", "relative_difference", "absolute_difference",
                   "rounding_bound", "within_rounding"]),
        write_csv(qdir / "chain_link_review.csv", chain_review,
                  ["country", "code", "year", "log_gap", "rounding_bound", "within_rounding", "clv20_previous", "clv20", "cp_previous", "pyp"]),
        write_csv(qdir / "ai_unclassified_by_country_wave.csv", quality.ai_unclassified_by_country_wave(ai_rows, prep.grains)),
        write_csv(qdir / "large_change_review.csv", review, ["grain", "country", "group", "year", "variable", "log_change", "flags"]),
        write_csv(qdir / "coverage_outcomes_by_unit.csv", quality.outcome_coverage_by_unit(outcomes)),
        write_csv(qdir / "coverage_outcomes_by_year.csv", quality.outcome_coverage_by_year(outcomes)),
        write_csv(qdir / "coverage_ai_by_unit.csv", ai_by_unit),
        write_csv(qdir / "coverage_ai_by_wave.csv", ai_by_wave),
        write_csv(qdir / "attrition.csv", attrition),
        write_csv(qdir / "feasibility_matrix.csv", matrix),
        write_csv(qdir / "panel_structure.csv", structure),
        write_csv(qdir / "ai_within_variation.csv", variation),
        write_csv(qdir / "merge_report.csv", merge_report.rows),
        write_csv(meta / "industry_crosswalk.csv", industry_crosswalk(ai_labels, sources.nace_codes, prep.grains)),
        write_csv(meta / "country_crosswalk.csv", country_crosswalk(countries, sources.labels["geo"])),
        write_csv(meta / "panel_inputs.csv", sources.inputs),
    ]
    files = {
        "outcomes_annual.csv": list(dict.fromkeys(k for r in outcomes for k in r)),
        "ai_survey_panel.csv": list(dict.fromkeys(k for r in ai_rows for k in r)),
        "eu_ai_economic_panel.csv": panel_fields,
    }
    written.append(write_csv(meta / "data_dictionary.csv", data_dictionary(files, sources.labels["indic_is"])))
    built_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    manifest_rows = [{"file": f"data/processed/{name}", "built_at_utc": built_at, "bytes": path.stat().st_size, "sha256": _sha256(path),
                      "rows": sum(1 for _ in path.open(encoding="utf-8")) - 1} for name, path in outputs.items()]
    written.append(write_csv(meta / "processed_manifest.csv", manifest_rows))
    return {"outputs": outputs, "written": written, "checks": checks, "manifest": manifest_rows, "merge": merge_report.rows,
            "ai_waves": sources.ai_waves, "n_inputs": len(sources.inputs)}
