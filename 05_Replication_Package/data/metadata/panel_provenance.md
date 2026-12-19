# Panel provenance and transformations

This note records how the panel files are derived from the raw Eurostat responses. It covers every transformation between the raw files and the processed CSVs. Variable definitions are in `data_dictionary.csv`; the industry mapping is in `industry_crosswalk.csv`; check results are in `panel_quality/`.

## 1. Reproduce

```
python -m aise verify        # raw files complete and unchanged
python -m aise build-panel   # rebuilds every file listed below
```

The build reads only the raw files recorded in `raw_manifest.csv`. It checks each file's SHA-256 before parsing and stops if any differs. Repeated builds produce byte-identical processed files; `processed_manifest.csv` and `data_version.csv` record their checksums. The build uses the Python standard library only and no randomness.

## 2. Inputs

`panel_inputs.csv` lists the 108 raw files read: one per dataset and member state for four datasets, all from retrieval `20261212T212513Z`. Each entry gives the raw path, SHA-256, Eurostat update stamp and value count. The EU27_2020 reference totals retrieved with the raw files are not used.

| Series in the panel | Dataset | Fixed dimensions | Unit |
|---|---|---|---|
| GVA, current prices | `nama_10_a64` | `na_item=B1G`, `unit=CP_MEUR` | million EUR |
| GVA, previous year's prices | `nama_10_a64` | `na_item=B1G`, `unit=PYP_MEUR` | million EUR |
| GVA, chain-linked volumes | `nama_10_a64` | `na_item=B1G`, `unit=CLV20_MEUR` | million EUR, reference year 2020 |
| Persons employed | `nama_10_a64_e` | `na_item=EMP_DC`, `unit=THS_PER` | thousand persons |
| Hours worked | `nama_10_a64_e` | `na_item=EMP_DC`, `unit=THS_HW` | thousand hours |
| Greenhouse gases | `env_ac_ainah_r2` | `airpol=GHG`, `unit=T` | tonnes CO2 equivalent |
| GHG, thousand tonnes (unit check only) | `env_ac_ainah_r2` | `airpol=GHG`, `unit=THS_T` | thousand tonnes |
| AI use indicators | `isoc_eb_ain2` | `unit=PC_ENT`, `size_emp=GE10` | % of enterprises with 10+ persons employed |

AI indicators read: `E_AI_TANY` (headline), `E_AI_TX` (no AI technology), the seven technologies published in every wave (`E_AI_TTM`, `E_AI_TSR`, `E_AI_TNLG`, `E_AI_TIR`, `E_AI_TML`, `E_AI_TPA`, `E_AI_TAR`) and `E_AI_TPVSG` (2025 only). Configuration: `config/data_preparation.toml`.

A cell that Eurostat sends with a status but no value (for example `|C` confidential or `u` low reliability) is kept as "suppressed" with its flag. A cell that is absent is "not published". Neither is ever replaced by zero or by an interpolated value.

## 3. Industry groups

Two analysis grains are built. Each is a set of non-overlapping survey industry groups with an exact NACE Rev. 2 counterpart.

- **National grain (13 groups):** the survey breakdown that every member state must publish: `C10-C18`, `C19-C23`, `C24_C25`, `C26-C33`, `D_E`, `F`, `G`, `H`, `I`, `J`, `L68`, `M`, `N`.
- **Detailed grain (30 groups):** the finest exactly matched survey groups.

Both grains cover the same NACE divisions, and no division is counted twice within a grain.

National accounts and emissions accounts do not publish every survey group as a code (for example `C10-C18` or `D_E`). For additive series, a group's value is therefore taken from:

1. the published cell, if it has a value; otherwise
2. the sum of an exact NACE decomposition listed in `src/data_preparation/crosswalk.py` (for example `C10-C18 = C10-C12 + C13-C15 + C16-C18`), provided that every part resolves.

The additive series are current prices, previous-year prices, persons, hours and tonnes. Partial sums are never used. Each value records its method (`*_source`), the codes summed (`*_codes`) and the union of their flags (`*_flags`). Where no exact value exists, `*_source` reads `missing: <reason>`, naming the component that blocks the sum.

AI shares are never summed or averaged across groups: a survey group enters the panel only if its own published share matches an analysis group exactly. Five survey groups have no exact counterpart and stay in the AI panel only: the two survey totals, the ICT sector, `I55` and `S951`. Seven groups overlap the grains and are kept for reference only.

## 4. Real gross value added

Chain-linked volumes are not additive, so they are never summed. For each country and group:

- **Published CLV20.** If the group is itself a published code with a chain-linked value in every year that has current prices, Eurostat's `CLV20_MEUR` series is used.
- **Chained from PYP/CP.** Otherwise the group's volume growth from t−1 to t is computed as ΣPYP(t) / ΣCP(t−1), summing over the same exact components in both years. This is the annual-overlap formula behind Eurostat's chain-linked series. The resulting index is set equal to current-price GVA in 2020 and chained forward and backward until a year is missing.

Flags: a chained level carries the flags of every input it depends on, namely current prices in 2020 and each annual link between 2020 and its year. A growth rate carries the flags of its own link only. A published CLV20 level carries Eurostat's flag for that cell.

At the national grain, the published series is used for F, G, H, I, J, M and N (27 countries each), for C24_C25 in 26 countries and for L68 in 24. The chained series is used for C10-C18, C19-C23, C26-C33 and D_E in all countries, plus one C24_C25 and three L68 cases.

Check (`validation_checks.csv`, `chain_link_review.csv`): across all published industry codes, the published CLV20 growth equals ln(PYP(t)/CP(t−1)) within 0.001 log points, or within the rounding bound of the four inputs, in 23,800 of 23,806 country-code-year cases. The 6 exceptions are Finland C19 (2021, 2023–2025) and Poland A03 (2016, 2024). The Finnish discrepancy is retained, not adjusted: Finland's C19-C23 is chained with the formula, so it follows the annual-overlap identity rather than Finland's published C19 volumes. In 2020 the real GVA level equals current-price GVA within 0.05 million EUR for all 1,118 units with both values.

## 5. Derived outcomes (annual panel, `outcomes_annual.csv`)

- `prod_hour_eur` = 1000 × real GVA / hours (EUR of 2020 chain-linked volume per hour).
- `prod_person_eur` = 1000 × real GVA / persons (EUR of 2020 chain-linked volume per person).

  These are distinct measures and are never substituted for one another. Levels are not comparable across countries because no price-level adjustment is made.
- `ghg_intensity_t_per_meur` = GHG tonnes / real GVA. This intensity is distinct from absolute emissions, `ghg_t`.
- `dln_*`: one-year log changes from t−1 to t. They are computed within each country and group in the annual panel, before any join; `change_elapsed_years` is 1 for all of them. A change requires positive levels in both years; otherwise it is left empty and the level is kept. Productivity and intensity changes are differences of the component log changes: for example `dln_prod_hour = dln_gva_real − dln_hours`.
- Flags of all inputs are carried into `*_flags`. Eurostat flags used in the data: `p` provisional, `e` estimated, `i` imputed by Eurostat, `b` break in series, `d` definition differs, `u` low reliability, `|C` confidential.

No multi-year outcome changes and no annualized rates are constructed in the panel files; the analysis stages build the windows they need.

## 6. AI survey panel (`ai_survey_panel.csv`)

The AI panel is one row per country, survey group (all 50) and wave (2021, 2023, 2024 and 2025): 5,400 rows. For each indicator it keeps the percentage, the flag and the status (`value`, `suppressed`, `not published`). Derived columns:

- `ai_tany_definition` and `ai_tany_provisionally_comparable`. Eurostat lists 8 technologies for the 2025 headline, including `E_AI_TPVSG`, which has no values before 2025; 2025 is not comparable with the earlier waves. For 2021–2024 the headline is taken to cover the 7 technology codes published in every wave. Because the same codes do not establish unchanged wording or coverage, and the model questionnaires have not been checked, the comparability of 2021, 2023 and 2024 is treated as provisional.
- `ai_tany_change_pp`, `ai_tany_change_from_wave`, `ai_tany_change_elapsed_years`: the change since the previous wave with a value, in percentage points. It is not annualized, and the elapsed years are stated (2 for 2021→2023).
- `ai_tany_change_provisionally_comparable`: false when either wave is 2025.
- `ai_tany_change_break_free`: false when the later value carries Eurostat's break flag `b`. This applies to France and Sweden in 2023 (all groups) and to four Dutch groups in 2025.
- `ai_unclassified_pp` = 100 − `E_AI_TANY` − `E_AI_TX`: the enterprises counted as neither users nor non-users.
- `ai_tany_among_classified_pct` = 100 × `E_AI_TANY` / (`E_AI_TANY` + `E_AI_TX`): a candidate sensitivity measure, which assumes that the unclassified resemble the classified.
- `ai_any7_lower_bound_pct`: the largest single share among the seven technology indicators published under the same codes in every wave, a lower bound for "any of the seven". Its comparability across waves is provisional, like the headline's.

## 7. Merge (`eu_ai_economic_panel.csv`)

The annual outcome panel is the left side. AI rows join on country, group and year = wave. Keys are unique on both sides (checked). Every AI row of an analysis group matches exactly one outcome row: 1,404 at the national grain and 3,240 at the detailed grain. No outcome row is dropped: there are 12,771 rows before and after the merge.

AI columns are empty in non-wave years and are not carried forward or interpolated. The `samples` column lists the candidate samples defined in `config/data_preparation.toml` that include each row. A matching year label does not mean that AI use preceded the outcome; timing is handled by the explicit alignments in `panel_quality/feasibility_matrix.csv`.

## 8. Outputs

| File | Rows | Checksum |
|---|---|---|
| `data/processed/outcomes_annual.csv` | 12,771 | `processed_manifest.csv`, `data_version.csv` |
| `data/processed/ai_survey_panel.csv` | 5,400 | `processed_manifest.csv`, `data_version.csv` |
| `data/processed/eu_ai_economic_panel.csv` | 12,771 | `processed_manifest.csv`, `data_version.csv` |
| `data/metadata/industry_crosswalk.csv`, `country_crosswalk.csv`, `data_dictionary.csv`, `panel_inputs.csv`, `processed_manifest.csv` | — | — |
| `data/metadata/panel_quality/*.csv` (14 tables) | — | — |

The files are CSV, UTF-8, with empty fields for missing values and `true`/`false` for booleans.
