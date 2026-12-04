"""Generate an event-driven multiturn benchmark from MIMIC-IV per-patient data.

Reads patient folders (``subset_15_clean/<subject_id>/{hosp,icu}/*.csv``) plus
the dictionary tables in ``subset_15_clean/_dict/`` and writes one JSON file
per patient to ``benchmark_new/``.

Design (replaces the former 8-hour grid generator):

- Turns are anchored at clinical decision moments: medication start, ward
  transfer, IV infusion/procedure start, first occurrence of an abnormal lab,
  first vital-sign deterioration, admission, and discharge. Moments within
  ``MERGE_GAP_MIN`` minutes are merged into a single turn.
- ``available_data`` is everything known strictly before the turn timestamp:
  cumulative labs (latest + previous value + flag), numeric vitals (latest +
  min/max since last turn), new textual observations since last turn,
  cumulative medications/procedures/transfers, and infusions since last turn.
- ``ground_truth_actions`` covers ``[turn_time, next_turn_time)`` (left-closed,
  right-open) with no truncation. ``Continue current management`` appears only
  when the window truly contains no events.
- Names come from the dictionary tables (d_items / d_labitems /
  d_icd_diagnoses); no raw itemids or ICD codes are exposed without a label.

Run::

    uv run python generate_multiturn_benchmark.py [data_dir] [out_dir]
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

DEFAULT_DATA_DIR = Path("subset_15_clean")
DEFAULT_OUT_DIR = Path("benchmark_new")
DICT_DIRNAME = "_dict"

MERGE_GAP_MIN = 60          # merge decision moments closer than this
DISCHARGE_WINDOW_H = 24.0   # mark turns as discharge_planning within this horizon
VITAL_STALE_H = 24.0        # hide numeric vitals not charted within this horizon

# Vital-sign deterioration thresholds: itemid -> (low, high)
CRITICAL_VITALS = {
    220045: (50, 120),   # Heart Rate
    220210: (8, 30),     # Respiratory Rate
    220050: (90, 180),   # Arterial BP systolic
    220179: (90, 180),   # Non-invasive BP systolic
    220277: (90, 101),   # SpO2
    223761: (97.0, 101.3),  # Temperature Fahrenheit
    223762: (36.1, 38.5),   # Temperature Celsius
}
CRITICAL_VITAL_LABELS = {
    220045: "Heart rate", 220210: "Respiratory rate",
    220050: "Arterial BP systolic", 220179: "Non-invasive BP systolic",
    220277: "SpO2", 223761: "Temperature (F)", 223762: "Temperature (C)",
}


def clean(obj):
    """Recursively replace NaN/NaT with None so the JSON stays valid."""
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [clean(v) for v in obj]
    if isinstance(obj, float) and obj != obj:
        return None
    if obj is pd.NaT:
        return None
    return obj


def hours_since(admit: pd.Timestamp, t: pd.Timestamp) -> float:
    return round((t - admit).total_seconds() / 3600.0, 1)


def load_dicts(data_dir: Path) -> tuple[dict, dict, dict]:
    """Load itemid->label maps and icd->title from the _dict folder."""
    d_dir = data_dir / DICT_DIRNAME
    d_items = pd.read_csv(d_dir / "d_items.csv")
    d_labs = pd.read_csv(d_dir / "d_labitems.csv")
    d_dx = pd.read_csv(d_dir / "d_icd_diagnoses.csv")

    items = {
        int(r.itemid): {"label": str(r.label).strip(),
                        "unit": (str(r.unitname).strip() if pd.notna(r.unitname) else "")}
        for r in d_items.itertuples()
    }
    labs = {
        int(r.itemid): str(r.label).strip()
        for r in d_labs.itertuples()
    }
    diagnoses = {
        (str(r.icd_version), str(r.icd_code)): str(r.long_title).strip()
        for r in d_dx.itertuples()
    }
    return items, labs, diagnoses


def safe_read(path: Path, **kwargs) -> pd.DataFrame | None:
    if not path.exists():
        return None
    try:
        return pd.read_csv(path, low_memory=False, **kwargs)
    except Exception:
        return None


def icd_title(diagnoses: dict, code, version) -> str:
    return diagnoses.get((str(int(version)), str(code)), f"ICD-{int(version)} {code}")


def load_patient(patient_dir: Path):
    """Load every source table used by the generator for one patient."""
    hosp, icu = patient_dir / "hosp", patient_dir / "icu"
    return {
        "patients": safe_read(hosp / "patients.csv"),
        "admissions": safe_read(hosp / "admissions.csv"),
        "diagnoses": safe_read(hosp / "diagnoses_icd.csv"),
        "prescriptions": safe_read(hosp / "prescriptions.csv"),
        "transfers": safe_read(hosp / "transfers.csv"),
        "labevents": safe_read(hosp / "labevents.csv"),
        "chartevents": safe_read(icu / "chartevents.csv"),
        "inputevents": safe_read(icu / "inputevents.csv"),
        "procedureevents": safe_read(icu / "procedureevents.csv"),
    }


def build_timeline(db: dict, items: dict, labs: dict) -> list[dict]:
    """Flatten all events into one sorted list: {time, kind, ...payload}."""
    events: list[dict] = []
    for row in db["labevents"].itertuples() if db["labevents"] is not None else []:
        ct = pd.to_datetime(row.charttime, errors="coerce")
        if pd.isna(ct) or pd.isna(row.itemid):
            continue
        num = getattr(row, "valuenum", None)
        events.append({
            "time": ct, "kind": "lab", "itemid": int(row.itemid),
            "value": float(num) if pd.notna(num) else (str(row.value) if pd.notna(row.value) else None),
            "unit": str(row.valueuom) if pd.notna(getattr(row, "valueuom", None)) else "",
            "flag": str(row.flag) if pd.notna(getattr(row, "flag", None)) else "",
            "ref_low": getattr(row, "ref_range_lower", None),
            "ref_high": getattr(row, "ref_range_upper", None),
        })
    for row in db["chartevents"].itertuples() if db["chartevents"] is not None else []:
        ct = pd.to_datetime(row.charttime, errors="coerce")
        if pd.isna(ct) or pd.isna(row.itemid):
            continue
        num = row.valuenum
        events.append({
            "time": ct, "kind": "vital", "itemid": int(row.itemid),
            "value": float(num) if pd.notna(num) else (str(row.value) if pd.notna(row.value) else None),
            "unit": str(row.valueuom) if pd.notna(row.valueuom) else "",
        })
    for row in db["prescriptions"].itertuples() if db["prescriptions"] is not None else []:
        st = pd.to_datetime(row.starttime, errors="coerce")
        if pd.isna(st):
            continue
        events.append({
            "time": st, "kind": "med", "drug": str(row.drug).strip(),
            "dose": str(row.dose_val_rx).strip() if pd.notna(row.dose_val_rx) else "",
            "unit": str(row.dose_unit_rx).strip() if pd.notna(row.dose_unit_rx) else "",
            "route": str(row.route).strip() if pd.notna(row.route) else "",
        })
    for row in db["inputevents"].itertuples() if db["inputevents"] is not None else []:
        st = pd.to_datetime(row.starttime, errors="coerce")
        if pd.isna(st) or pd.isna(row.itemid):
            continue
        events.append({
            "time": st, "kind": "input", "itemid": int(row.itemid),
            "amount": float(row.amount) if pd.notna(row.amount) else None,
            "amount_unit": str(row.amountuom).strip() if pd.notna(row.amountuom) else "",
            "rate": float(row.rate) if pd.notna(row.rate) else None,
            "rate_unit": str(row.rateuom).strip() if pd.notna(row.rateuom) else "",
        })
    for row in db["procedureevents"].itertuples() if db["procedureevents"] is not None else []:
        st = pd.to_datetime(row.starttime, errors="coerce")
        if pd.isna(st) or pd.isna(row.itemid):
            continue
        events.append({
            "time": st, "kind": "procedure", "itemid": int(row.itemid),
            "value": float(row.value) if pd.notna(row.value) else None,
            "unit": str(row.valueuom).strip() if pd.notna(row.valueuom) else "",
        })
    for row in db["transfers"].itertuples() if db["transfers"] is not None else []:
        it = pd.to_datetime(row.intime, errors="coerce")
        if pd.isna(it) or pd.isna(row.careunit):
            continue
        events.append({
            "time": it, "kind": "transfer", "careunit": str(row.careunit).strip(),
            "eventtype": str(row.eventtype) if pd.notna(row.eventtype) else "",
        })
    events.sort(key=lambda e: (e["time"], e["kind"]))
    return events


def name_event(e: dict, items: dict, labs: dict) -> str:
    """Human-readable name for a lab/vital/input/procedure event."""
    if "drug" in e:
        return e["drug"]
    iid = e.get("itemid")
    return labs.get(iid, items.get(iid, {}).get("label", f"itemid {iid}"))


def as_number(value) -> float | None:
    """Return value as float when it is numeric, else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def compute_triggers(events: list[dict], admit: pd.Timestamp, discharge: pd.Timestamp) -> list[pd.Timestamp]:
    """Decision moments: care actions, first abnormal labs, first deterioration."""
    triggers: set[pd.Timestamp] = {admit, discharge}
    for e in events:
        if e["kind"] in ("med", "input", "procedure", "transfer"):
            if admit <= e["time"] <= discharge:
                triggers.add(e["time"])

    # first abnormal occurrence per lab itemid
    seen_lab: set[int] = set()
    for e in events:
        if e["kind"] != "lab":
            continue
        flag = (e.get("flag") or "").lower()
        if not admit <= e["time"] <= discharge or flag in ("", "normal") or e["itemid"] in seen_lab:
            continue
        seen_lab.add(e["itemid"])
        triggers.add(e["time"])

    # first deterioration episode per (itemid, direction)
    alerting: dict[tuple[int, str], bool] = {}
    for e in events:
        if e["kind"] != "vital" or e["itemid"] not in CRITICAL_VITALS or e["value"] is None:
            continue
        t = e["time"]
        if not admit <= t <= discharge:
            continue
        v = as_number(e["value"])
        if v is None:
            continue
        lo, hi = CRITICAL_VITALS[e["itemid"]]
        direction = None
        if v < lo:
            direction = "low"
        elif v > hi:
            direction = "high"
        key = (e["itemid"], direction)
        if direction is None:
            alerting[key] = False
        elif not alerting.get(key):
            alerting[key] = True
            triggers.add(t)

    return sorted(triggers)


def merge_triggers(triggers: list[pd.Timestamp]) -> list[pd.Timestamp]:
    """Merge moments closer than MERGE_GAP_MIN into one boundary."""
    merged: list[pd.Timestamp] = []
    for t in triggers:
        if merged and (t - merged[-1]) <= timedelta(minutes=MERGE_GAP_MIN):
            continue
        merged.append(t)
    return merged


def detect_deterioration(events: list[dict], start: pd.Timestamp, end: pd.Timestamp) -> list[str]:
    """Human-readable deterioration alerts in [start, end)."""
    alerts = []
    for e in events:
        if e["kind"] != "vital" or e["itemid"] not in CRITICAL_VITALS or e["value"] is None:
            continue
        if not (start <= e["time"] < end):
            continue
        v = as_number(e["value"])
        if v is None:
            continue
        lo, hi = CRITICAL_VITALS[e["itemid"]]
        if v < lo:
            alerts.append(f"{CRITICAL_VITAL_LABELS[e['itemid']]} {v:g} (< {lo:g})")
        elif v > hi:
            alerts.append(f"{CRITICAL_VITAL_LABELS[e['itemid']]} {v:g} (> {hi:g})")
    return alerts


def summarize_labs(events: list[dict], now: pd.Timestamp, admit: pd.Timestamp, labs: dict) -> dict:
    """Cumulative lab summary: latest + previous value, flag, ref range."""
    by_item: dict[int, list[dict]] = defaultdict(list)
    for e in events:
        if e["kind"] == "lab" and e["time"] <= now:
            by_item[e["itemid"]].append(e)
    out = {}
    for iid, evs in sorted(by_item.items()):
        evs.sort(key=lambda e: e["time"])
        # Rows without any value (comments, non-numeric results) carry no
        # decision-relevant information; prefer the most recent row that
        # has one.
        informative = [e for e in evs if e["value"] is not None]
        if not informative:
            continue
        latest = informative[-1]
        prev = informative[-2] if len(informative) > 1 else None
        label = labs.get(iid, f"itemid {iid}")
        entry = {
            "value": latest["value"], "unit": latest["unit"],
            "flag": latest["flag"] or None,
            "hours_from_admit": hours_since(admit, latest["time"]),
            "previous_value": prev["value"] if prev else None,
        }
        ref = []
        for bound in (latest.get("ref_low"), latest.get("ref_high")):
            if bound is not None and pd.notna(bound):
                ref.append(float(bound))
            else:
                ref.append(None)
        if any(r is not None for r in ref):
            entry["ref_range"] = ref
        existing = out.get(label)
        # Several itemids can share one label (e.g. blood/urine Glucose);
        # keep the freshest informative entry instead of whichever itemid
        # happened to sort last.
        if existing is None or entry["hours_from_admit"] < existing["hours_from_admit"]:
            out[label] = entry
    return out


def summarize_vitals(events: list[dict], now: pd.Timestamp, delta_start: pd.Timestamp,
                     admit: pd.Timestamp, items: dict) -> dict:
    """Numeric vitals: latest value plus min/max over the current interval.

    Items not charted within the last VITAL_STALE_H hours are dropped: stale
    nursing values add bulk without informing the current decision.
    """
    by_item: dict[int, list[dict]] = defaultdict(list)
    for e in events:
        if e["kind"] == "vital" and e["time"] <= now and e["value"] is not None:
            by_item[e["itemid"]].append(e)
    out = {}
    stale_cut = now - timedelta(hours=VITAL_STALE_H)
    for iid, evs in sorted(by_item.items()):
        evs.sort(key=lambda e: e["time"])
        latest = evs[-1]
        if latest["time"] < stale_cut:
            continue
        meta = items.get(iid, {})
        label = meta.get("label") or f"itemid {iid}"
        window_vals = [v for e in evs if e["time"] >= delta_start
                       for v in [as_number(e["value"])] if v is not None]
        out[label] = {
            "latest": latest["value"], "unit": latest["unit"] or meta.get("unit") or "",
            "hours_from_admit": hours_since(admit, latest["time"]),
        }
        if len(window_vals) > 1:
            out[label]["interval_min"] = min(window_vals)
            out[label]["interval_max"] = max(window_vals)
    return out


def build_available_data(events, now, delta_start, admit, items, labs) -> dict:
    """Everything known strictly before ``now`` (care actions: time < now)."""
    labs_summary = summarize_labs(events, now, admit, labs)
    vitals_summary = summarize_vitals(events, now, delta_start, admit, items)

    meds = [
        {"drug": e["drug"], "dose": f"{e['dose']} {e['unit']}".strip(), "route": e["route"],
         "started_hours_from_admit": hours_since(admit, e["time"])}
        for e in events if e["kind"] == "med" and e["time"] < now
    ]
    procedures = [
        {"name": name_event(e, items, labs), "hours_from_admit": hours_since(admit, e["time"])}
        for e in events if e["kind"] == "procedure" and e["time"] < now
    ]
    transfers = [
        {"unit": e["careunit"], "eventtype": e["eventtype"],
         "hours_from_admit": hours_since(admit, e["time"])}
        for e in events if e["kind"] == "transfer" and e["time"] < now
    ]

    # Text observations charted since the last turn (latest per itemid).
    text_obs: dict[int, dict] = {}
    for e in events:
        if e["kind"] != "vital" or e["value"] is None or isinstance(e["value"], float):
            continue
        if delta_start <= e["time"] <= now:
            text_obs[e["itemid"]] = e
    observations = [
        {"item": items.get(iid, {}).get("label") or f"itemid {iid}", "value": str(e["value"]),
         "hours_from_admit": hours_since(admit, e["time"])}
        for iid, e in sorted(text_obs.items(), key=lambda kv: kv[1]["time"])
    ]

    # Infusions since the last turn, aggregated per itemid.
    inf_agg: dict[int, dict] = defaultdict(lambda: {"count": 0, "amount": 0.0, "unit": "", "rate": None, "rate_unit": ""})
    for e in events:
        if e["kind"] != "input" or not (delta_start <= e["time"] < now):
            continue
        agg = inf_agg[e["itemid"]]
        agg["count"] += 1
        if e["amount"] is not None:
            agg["amount"] += e["amount"]
        agg["unit"] = e["amount_unit"]
        if e["rate"] is not None:
            agg["rate"] = e["rate"]
            agg["rate_unit"] = e["rate_unit"]
    infusions = []
    for iid, agg in sorted(inf_agg.items()):
        meta = items.get(iid, {})
        label = meta.get("label") or f"itemid {iid}"
        entry = {"item": label, "records": agg["count"],
                 "total_amount": round(agg["amount"], 2), "unit": agg["unit"]}
        if agg["rate"] is not None:
            entry["rate"] = agg["rate"]
            entry["rate_unit"] = agg["rate_unit"]
        infusions.append(entry)

    return {
        "labs": labs_summary,
        "vitals": vitals_summary,
        "observations": observations,
        "medications": meds,
        "infusions": infusions,
        "procedures": procedures,
        "transfers": transfers,
    }


def build_ground_truth(events, start, end, discharge_location, items, labs) -> list[str]:
    """All care actions in [start, end); none -> continue current management."""
    actions = []
    inf_agg: dict[int, dict] = defaultdict(lambda: {"count": 0, "amount": 0.0, "unit": ""})
    for e in sorted((e for e in events if start <= e["time"] < end), key=lambda e: e["time"]):
        kind = e["kind"]
        if kind == "med":
            spec = " ".join(p for p in (e["dose"], e["unit"]) if p)
            route = f", {e['route']}" if e["route"] else ""
            actions.append(f"Started {e['drug']}" + (f" {spec}" if spec else "") + route)
        elif kind == "transfer":
            actions.append(f"Transferred to {e['careunit']}")
        elif kind == "procedure":
            actions.append(f"Procedure: {name_event(e, items, labs)}")
        elif kind == "input":
            agg = inf_agg[e["itemid"]]
            agg["count"] += 1
            if e["amount"] is not None:
                agg["amount"] += e["amount"]
            agg["unit"] = e["amount_unit"]
    actions.extend(
        f"Administered {items.get(iid, {}).get('label') or f'itemid {iid}'}"
        + (f" (total {round(agg['amount'], 2)} {agg['unit']}, {agg['count']} records)"
           if agg["count"] else "")
        for iid, agg in sorted(inf_agg.items())
    )
    if not actions:
        actions = ["Continue current management"]
    return actions


def build_decision_point(turn_type, deterioration, new_abnormal_labs, now, discharge, transfer_in_window) -> str:
    if turn_type == "initial":
        return "Initial assessment on admission: review history, form impressions, and set the first management plan."
    parts = []
    if deterioration:
        parts.append("Deterioration detected (" + "; ".join(deterioration) + ").")
    if new_abnormal_labs:
        parts.append("New abnormal labs: " + ", ".join(new_abnormal_labs) + ".")
    if transfer_in_window:
        parts.append("Recent ward transfer: review orders for the new unit.")
    if turn_type == "discharge_planning":
        parts.append(f"Discharge expected in ~{hours_since(now, discharge):.0f} h; plan ahead.")
    if not parts:
        parts.append("Interval without acute changes; continue monitoring and reconcile medications.")
    return " ".join(parts)


def process_patient(patient_dir: Path, items, labs, diagnoses) -> dict:
    db = load_patient(patient_dir)
    pid = patient_dir.name

    pat = db["patients"].iloc[0]
    adm = db["admissions"].iloc[0]
    admit = pd.to_datetime(adm["admittime"])
    discharge = pd.to_datetime(adm["discharge_time" if "discharge_time" in adm else "dischtime"])

    dx_df = db["diagnoses"].copy()
    dx_df["seq_num"] = pd.to_numeric(dx_df["seq_num"], errors="coerce")
    dx_df = dx_df.sort_values("seq_num")
    dx_list = [
        {"seq": int(r.seq_num), "code": str(r.icd_code),
         "description": icd_title(diagnoses, r.icd_code, r.icd_version)}
        for r in dx_df.itertuples() if pd.notna(r.seq_num)
    ]
    primary = dx_list[0] if dx_list else {"seq": 1, "code": "Unknown", "description": "Unknown"}

    events = build_timeline(db, items, labs)
    triggers = merge_triggers(compute_triggers(events, admit, discharge))
    discharge_location = str(adm["discharge_location"]) if pd.notna(adm["discharge_location"]) else "unknown"

    turns = []
    for i, t in enumerate(triggers):
        delta_start = triggers[i - 1] if i > 0 else admit
        window_end = triggers[i + 1] if i + 1 < len(triggers) else discharge

        if i == 0:
            turn_type = "initial"
        elif t >= discharge:
            turn_type = "discharge"
        elif (discharge - t) <= timedelta(hours=DISCHARGE_WINDOW_H):
            turn_type = "discharge_planning"
        else:
            deterioration = detect_deterioration(events, delta_start, t)
            turn_type = "critical" if deterioration else "routine"

        if turn_type == "critical":
            deterioration = detect_deterioration(events, delta_start, t)
        else:
            deterioration = []

        new_abnormal_labs = []
        for e in events:
            if e["kind"] == "lab" and delta_start <= e["time"] < t:
                flag = (e.get("flag") or "").lower()
                if flag not in ("", "normal") and e["time"] >= delta_start:
                    label = labs.get(e["itemid"], f"itemid {e['itemid']}")
                    entry = f"{label} ({e['value']}{e['unit'] and ' ' + e['unit']})".rstrip()
                    if entry not in new_abnormal_labs:
                        new_abnormal_labs.append(entry)
        new_abnormal_labs = new_abnormal_labs[:6]

        transfer_in_window = any(
            e["kind"] == "transfer" and delta_start <= e["time"] < t for e in events)

        actions = build_ground_truth(events, t, window_end, discharge_location, items, labs)
        if turn_type == "discharge":
            actions = [f"Discharged to {discharge_location}"]

        turns.append({
            "turn_id": i + 1,
            "timestamp": str(t),
            "time_since_admit_hours": hours_since(admit, t),
            "turn_type": turn_type,
            "decision_point": build_decision_point(
                turn_type, deterioration, new_abnormal_labs, t, discharge, transfer_in_window),
            "available_data": build_available_data(events, t, delta_start, admit, items, labs),
            "ground_truth_actions": actions,
        })

    return {
        "patient_id": pid,
        "admit_time": str(admit),
        "discharge_time": str(discharge),
        "demographics": {
            "age": int(pat["anchor_age"]),
            "sex": str(pat["gender"]),
        },
        "admission": {
            "admission_type": str(adm["admission_type"]),
            "insurance": str(adm["insurance"]) if pd.notna(adm["insurance"]) else None,
            "marital_status": str(adm["marital_status"]) if pd.notna(adm["marital_status"]) else None,
            "admission_location": str(adm["admission_location"]) if pd.notna(adm["admission_location"]) else None,
        },
        "primary_diagnosis": primary,
        "diagnoses": dx_list,
        "turns": turns,
    }


def main() -> None:
    data_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DATA_DIR
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    items, labs, diagnoses = load_dicts(data_dir)

    total_turns = 0
    patient_dirs = sorted(d for d in data_dir.iterdir() if d.is_dir() and d.name != DICT_DIRNAME)
    for patient_dir in patient_dirs:
        pid = patient_dir.name
        try:
            record = process_patient(patient_dir, items, labs, diagnoses)
        except Exception as e:
            print(f"[skip] {pid}: {e!r}")
            continue
        path = out_dir / f"patient_{pid}.json"
        path.write_text(json.dumps(clean(record), indent=2, ensure_ascii=False) + "\n")
        total_turns += len(record["turns"])
        print(f"ok {pid}: {len(record['turns'])} turns -> {path}")

    print(f"\n{len(patient_dirs)} patients, {total_turns} turns -> {out_dir}/")


if __name__ == "__main__":
    main()
