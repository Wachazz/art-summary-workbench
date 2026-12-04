# ART Summary Workbench, version 2

Research prototype for a master's dissertation. BART was fine tuned and tested on 500 real, approved ART clinic records from Chitungwiza City Health. Only the scores are published here (see BART below). The patient records stay on the approved study computers, so the sample files in this repository are made up. Not for clinical use.

## Run
    pip install -r requirements.txt
    streamlit run streamlit_app.py
    python tests/test_all.py

## Tabs
| Tab | Chapter 3 | Saves to |
|---|---|---|
| 1. Essential features | 3.8 panel, 4 point scale, I-CVI | study/feature_ratings.csv |
| 2. Summariser | 3.9, 3.11.4 baselines, 3.12.2 audit | |
| Gold summaries | 3.10 | study/gold_summaries.csv |
| 3a. Clinician ratings | 3.12.3 blind ratings and harm | study/ratings.csv |
| 3b. Review time | 3.12.4 crossover and 8 questions | study/reviews.csv |
| Results | 3.12 analysis and acceptance criteria | |
| Test a file | upload sample notes | |


## Clinic data (approved computer only)
clinic_data_tool turns patient, visit and summary tables into the app's format. See clinic_data_tool/HOW_TO_USE.txt.
Then start the app with RUN_CLINIC.bat followed by the path to art_clinic_records.csv. It opens on this computer only.
Never put clinic files in this repository or on the public app.

## BART
BART-base was fine tuned and tested on 500 real, approved clinic records (350 train, 75 validation, 75 test, split by
patient, three seeds). Only the summary scores are published, in results/clinic_run_scores.csv. The records and the
model outputs for them stay on the study computers and are never added to this repository.
Mean over seeds 1 to 3 on the 75 test patients, scored against the reference summaries supplied with the clinic records:
BART ROUGE-1 0.403, ROUGE-2 0.194, ROUGE-L 0.398. The template baseline scored 0.403, 0.194 and 0.398. BART reproduced
the template wording exactly for 222 of 225 test summaries. BART was trained on the clinician-written summaries and did
not beat the template. Why the outputs matched the template has not been established.
Before the real records were released, the training code was tested on made-up sample data. That run is in the predictions
folder.
To repeat the run, open train_on_colab.ipynb or run train_bart.py on a GPU machine. Real records must be run on an
approved computer.

## Test files
- test_data/ART_synthetic_clinical_dataset.csv: 400 made-up patient snapshots in four care stages
  (280 train, 60 validation, 60 test) with an answer key. Columns are described in test_data/ART_dataset_guide.md.
  Its wording matches the reader's rules, so scores on it are a software check.
- test_data/art_test_dataset.csv: 40 made-up records in wording the rules were built for. The reader scored 100%.
  This is a software check and says nothing about real notes.
- test_data/art_hard_notes.csv: 6 notes in clinic shorthand the rules were not built for. The reader misses
  several facts (TB screen and next appointment 3 of 6 correct).

## Still to do
- De-identification pipeline (3.7)
- BART trained on clinician-written gold summaries (silver against silver plus gold), BioBART and zero-shot results
- Clinician-resolved abbreviation list (3.9.2)
- Record sets matched on care stage and length (3.12.4)
- WHO stage and viral load history in the coded block. Longformer check (3.9.3)
- Separate logins and encrypted storage. Anyone using the app can open every tab, including the scorer panel
- Confirm the suppression threshold (set to below 1000 copies/mL in facts.py)
- Final kappa on the 30 summary audit subset and the human ceiling for key fields

