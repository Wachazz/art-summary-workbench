# ART synthetic clinical dataset

400 computer generated patient snapshots for building and testing the ART Summary Workbench. No record describes a real person, so results from this file cannot be reported as findings about real patients. Clinical values are plausible but have not been reviewed by a clinician.

| Care stage | Train | Validation | Test | Total |
|---|---|---|---|---|
| Initiation | 56 | 12 | 12 | 80 |
| Stable follow up | 84 | 18 | 18 | 120 |
| Regimen switch | 70 | 15 | 15 | 100 |
| Treatment failure | 70 | 15 | 15 | 100 |
| Total | 280 | 60 | 60 | 400 |

## Columns

| Column | Meaning |
|---|---|
| record_id | Study ID, SYN ART 0001 style. Not a clinic number. |
| split | train, validation or test. One patient per record. |
| care_stage | initiation, stable follow-up, regimen switch or treatment failure |
| age_band | 0-14, 15-24, 25-49 or 50+ |
| age | Same as age_band, kept because the app reads this column |
| sex | F or M |
| art_start_date | Date ART began |
| n_visits | Visits in the snapshot |
| last_visit_date | Index visit date |
| current_regimen | Regimen at the index visit |
| regimen_changed_from | Previous regimen, or none |
| change_reason | Reason for change, or none |
| viral_load_copies_ml | Latest viral load |
| viral_load_date | Date of that result |
| viral_load_status | suppressed below 1000, otherwise not suppressed |
| cd4_cells_mm3 | Latest CD4 count |
| who_stage | WHO clinical stage |
| adherence | good, fair or poor |
| missed_doses_past_month | Reported missed doses |
| eac_sessions | Enhanced adherence counselling sessions |
| tb_screen | negative or positive |
| tpt_status | TB preventive therapy |
| cotrimoxazole | Cotrimoxazole status |
| allergy | Allergy, or none |
| comorbidity | Comorbidity, or none |
| pregnancy_status | Pregnancy or breastfeeding status |
| next_appointment | Next review date |
| source_text | Visit notes, oldest first, each starting [date] |
| reference_summary | Rule written summary. Not written or checked by a clinician. |
| expected_regimen | Correct answer used to score the fact reader |
| expected_viral_load | Correct answer used to score the fact reader |
| expected_cd4 | Correct answer used to score the fact reader |
| expected_adherence | Correct answer used to score the fact reader |
| expected_tb_screen | Correct answer used to score the fact reader |
| expected_allergy | Correct answer used to score the fact reader |
| expected_comorbidity | Correct answer used to score the fact reader |
| expected_next_appointment | Correct answer used to score the fact reader |
