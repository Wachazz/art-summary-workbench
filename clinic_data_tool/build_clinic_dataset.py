"""Turns three clinic tables (patients, visits, summaries) into the app's record format.

    python build_clinic_dataset.py INPUT_FOLDER OUTPUT_FOLDER

Run it on the approved computer only. It works offline, uses only standard Python,
never fills in a missing value and never invents a record or a summary."""
import csv
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path

PATIENT_COLS = ["study_id", "age_band", "sex", "art_start_date", "care_stage", "index_visit_date"]
VISIT_COLS = ["study_id", "visit_date", "visit_type", "regimen", "change_reason", "viral_load", "viral_load_date",
              "cd4", "who_stage", "adherence", "tb_screen", "tpt", "allergy", "comorbidity", "next_appointment", "note_text"]
SUMMARY_COLS = ["study_id", "clinician_code", "summary"]
OUT_COLS = ["record_id", "split", "care_stage", "age", "sex", "art_start_date", "n_visits", "last_visit_date",
            "current_regimen", "regimen_changed_from", "viral_load_copies_ml", "viral_load_status", "viral_load_date",
            "cd4_cells_mm3", "adherence", "tb_screen", "allergy", "comorbidity", "next_appointment",
            "word_count_source", "source_text", "reference_summary"]
# train, validation, test (Table 3.3)
FRAME = {"initiation": (56, 12, 12), "stable follow-up": (84, 18, 18),
         "regimen switch": (70, 15, 15), "treatment failure": (70, 15, 15)}
IDENTIFIERS = {"possible phone number": r"(?<!\d)(?:\+?263|0)[\s-]?7(?:[\s-]?\d){8}(?!\d)",
               "possible national ID number": r"\b\d{2}[\s-]?\d{6,7}[\s-]?[A-Za-z][\s-]?\d{2}\b",
               "email address": r"[\w.+-]+@[\w-]+\.\w+"}


def read(path, cols):
    if not path.exists():
        sys.exit(f"Missing file: {path}")
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        text = path.read_text(encoding="cp1252")
    reader = csv.DictReader(text.splitlines(keepends=True))
    missing = [c for c in cols if c not in (reader.fieldnames or [])]
    if missing:
        sys.exit(f"{path.name} lacks these columns: {', '.join(missing)}")
    return [{c: (row[c] or "").strip() for c in cols} for row in reader if any((v or "").strip() for v in row.values() if isinstance(v, str))]


def to_date(value):
    for form in ("%Y-%m-%d", "%d/%m/%Y"):
        try:
            return datetime.strptime(value, form).date()
        except ValueError:
            pass
    return None


def number(value):
    """Viral load as a number. 'not detected' counts as 0. None when it cannot be read."""
    v = value.lower().replace(",", "").replace(" ", "")
    if v in ("notdetected", "undetectable", "tnd", "targetnotdetected"):
        return 0
    m = re.fullmatch(r"<?(\d+)", v)
    return int(m.group(1)) if m else None


def latest(visits, col):
    return next((v[col] for v in reversed(visits) if v[col]), "")


def build_record(p, visits):
    """Returns (record, None) or (None, reason for rejection)."""
    stage = p["care_stage"].lower().replace("follow up", "follow-up")
    start, index = to_date(p["art_start_date"]), to_date(p["index_visit_date"])
    if stage not in FRAME:
        return None, "care_stage must be initiation, stable follow up, regimen switch or treatment failure"
    if not start or not index:
        return None, "art_start_date or index_visit_date is missing or unreadable"
    if any(not v["date"] for v in visits):
        return None, "a visit_date is missing or unreadable"
    if len({v["date"] for v in visits}) != len(visits):
        return None, "two rows share one visit date, merge them"
    visits = sorted((v for v in visits if v["date"] <= index), key=lambda v: v["date"])
    if not visits or visits[-1]["date"] != index:
        return None, "no visit matches index_visit_date"
    if len(visits) < 2:
        return None, "fewer than 2 visits up to the index visit"
    if not any(len(v["note_text"].split()) >= 15 for v in visits):
        return None, "no note of 15 words or more"
    for v in visits:
        for col in ("note_text", "change_reason", "allergy", "comorbidity"):
            for label, pattern in IDENTIFIERS.items():
                if re.search(pattern, v[col]):
                    return None, f"{label} in {col} on {v['date']}, remove it"
        if v["viral_load"] and number(v["viral_load"]) is None:
            return None, f"unreadable viral_load on {v['date']}"
        for col in ("viral_load_date", "next_appointment"):
            if v[col] and not to_date(v[col]):
                return None, f"unreadable {col} on {v['date']}"

    loads = []  # (result date, value, visit date)
    for v in visits:
        if v["viral_load"]:
            when = to_date(v["viral_load_date"]) or v["date"]
            if when <= index:
                loads.append((when, number(v["viral_load"]), v["date"]))
    loads.sort()
    regimens = [(v["date"], re.sub(r"/R\b", "/r", v["regimen"].upper())) for v in visits if v["regimen"]]
    current = regimens[-1][1] if regimens else ""
    previous = next((r for _, r in reversed(regimens) if r != current), "none" if regimens else "")
    changes = [d for (d, r), (_, before) in zip(regimens[1:], regimens) if r != before]

    if stage == "initiation" and (len(visits) != 2 or visits[0]["date"] < start):
        return None, "initiation must hold the start visit and the first follow up only"
    if stage == "stable follow-up":
        if not loads or loads[-1][1] >= 1000:
            return None, "stable follow up needs a latest viral load below 1,000"
        if any(d > index - timedelta(days=183) for d in changes):
            return None, "regimen changed in the previous 6 months"
    if stage == "regimen switch" and index not in changes:
        return None, "no regimen change recorded at the index visit"
    if stage == "treatment failure" and not any(n >= 1000 and seen < index for _, n, seen in loads):
        return None, "no viral load of 1,000 or more before the index visit"

    parts = []
    for v in visits:
        note = " ".join(v["note_text"].split())
        note = re.sub(r"\[(\d{4}-\d\d-\d\d)\]", r"(\1)", note)  # keep visit markers unambiguous
        parts.append(f"[{v['date']}] {note}".strip())
    source = " ".join(parts)
    vl = loads[-1] if loads else None
    nxt = to_date(visits[-1]["next_appointment"])
    return dict(record_id=p["study_id"], split="", care_stage=stage, age=p["age_band"], sex=p["sex"].upper(),
                art_start_date=str(start), n_visits=len(visits), last_visit_date=str(index),
                current_regimen=current, regimen_changed_from=previous,
                viral_load_copies_ml=str(vl[1]) if vl else "",
                viral_load_status="" if not vl else ("suppressed" if vl[1] < 1000 else "not suppressed"),
                viral_load_date=str(vl[0]) if vl else "", cd4_cells_mm3=latest(visits, "cd4"),
                adherence=latest(visits, "adherence").lower(), tb_screen=latest(visits, "tb_screen").lower(),
                allergy=latest(visits, "allergy"), comorbidity=latest(visits, "comorbidity"),
                next_appointment=str(nxt) if nxt else "",
                word_count_source=len(re.sub(r"\[[\d-]+\]", "", source).split()),
                source_text=source, reference_summary=""), None


def assign_splits(records, seed=2026):
    """Split by patient inside each care stage. Extra eligible patients become 'reserve'."""
    rng, notes = random.Random(seed), []
    for stage, (train, val, test) in FRAME.items():
        group = sorted((r for r in records if r["care_stage"] == stage), key=lambda r: r["record_id"])
        rng.shuffle(group)
        need = train + val + test
        if len(group) < need:
            notes.append(f"{stage}: {len(group)} eligible, {need} needed. No split assigned for this group.")
            continue
        labels = ["train"] * train + ["validation"] * val + ["test"] * test
        for i, r in enumerate(group):
            r["split"] = labels[i] if i < need else "reserve"
    return notes


def write(path, cols, rows):
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def main(src, out):
    src, out = Path(src), Path(out)
    patients = read(src / "patients.csv", PATIENT_COLS)
    visits = read(src / "visits.csv", VISIT_COLS)
    summaries = read(src / "summaries.csv", SUMMARY_COLS)
    by_id = defaultdict(list)
    for v in visits:
        v["date"] = to_date(v["visit_date"])
        by_id[v["study_id"]].append(v)
    counts = Counter(p["study_id"] for p in patients)
    records, rejected = [], []
    for p in patients:
        sid = p["study_id"]
        if not sid or counts[sid] > 1:
            rec, why = None, "study_id is blank or repeated in patients.csv"
        else:
            rec, why = build_record(p, by_id.get(sid, []))
        if rec:
            records.append(rec)
        else:
            rejected.append({"study_id": sid, "reason": why})
    rejected += [{"study_id": s, "reason": "in visits.csv but not in patients.csv"} for s in sorted(set(by_id) - set(counts))]
    notes = assign_splits(records)

    by_record = {r["record_id"]: r for r in records}
    gold = []
    for s in sorted(summaries, key=lambda s: (s["study_id"], s["clinician_code"])):
        r = by_record.get(s["study_id"])
        if not s["summary"]:
            continue
        if not r:
            notes.append(f"Summary ignored, {s['study_id']} is not an accepted record.")
            continue
        if len(s["summary"].split()) > 120:
            notes.append(f"Summary over 120 words, not used: {s['study_id']} by {s['clinician_code']}.")
            continue
        if any(re.search(p, s["summary"]) for p in IDENTIFIERS.values()):
            notes.append(f"Summary holds a possible identifier, not used: {s['study_id']}.")
            continue
        gold.append({"record_id": s["study_id"], "split": r["split"], "clinician_code": s["clinician_code"], "summary": s["summary"]})
        r["reference_summary"] = r["reference_summary"] or s["summary"]

    out.mkdir(parents=True, exist_ok=True)
    write(out / "art_clinic_records.csv", OUT_COLS, records)
    write(out / "gold_summaries.csv", ["record_id", "split", "clinician_code", "summary"], gold)
    write(out / "rejected.csv", ["study_id", "reason"], rejected)
    table = Counter((r["care_stage"], r["split"] or "unassigned") for r in records)
    lines = [f"Accepted: {len(records)}", f"Rejected: {len(rejected)}", f"Clinician summaries used: {len(gold)}"]
    lines += [f"{stage}, {split}: {n}" for (stage, split), n in sorted(table.items())]
    lines += notes + ["Names inside notes are NOT detected automatically. Check a sample by hand."]
    (out / "report.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
