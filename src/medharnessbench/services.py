"""Read-only clinical query services over the MIMIC-IV patient store.

Each function ensures the requested patient's CSVs are loaded into the
shared SQLite store, then runs parameterized SQL. All return values are
JSON-serializable ``dict``/``list`` structures; missing values are ``None``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from medharnessbench.store import PatientStore


def get_demographics(store: PatientStore, subject_id: str) -> dict[str, Any]:
    """Return patient demographics and the list of hospital admissions.

    Args:
        store: The shared patient store.
        subject_id: MIMIC-IV subject identifier.

    Returns:
        Dict with ``patient`` (gender, anchor_age, anchor_year, dod) and
        ``admissions`` (one entry per hadm_id with admit/discharge times,
        admission type, insurance, race, and hospital_expire_flag).
    """
    store.ensure_loaded(subject_id)
    patient_rows = store.query(
        "SELECT subject_id, gender, anchor_age, anchor_year, "
        "anchor_year_group, dod FROM patients WHERE subject_id = ?",
        (subject_id,),
    )
    admissions = store.query(
        "SELECT hadm_id, admittime, dischtime, deathtime, admission_type, "
        "admission_location, discharge_location, insurance, language, "
        "marital_status, race, hospital_expire_flag "
        "FROM admissions WHERE subject_id = ? ORDER BY admittime",
        (subject_id,),
    )
    return {
        "patient": patient_rows[0] if patient_rows else None,
        "admissions": admissions,
    }


def get_labs(
    store: PatientStore,
    subject_id: str,
    hadm_id: int | None = None,
    itemid: int | None = None,
    hours: float | None = None,
) -> list[dict[str, Any]]:
    """Return laboratory results, newest admission first ordering by charttime.

    Args:
        store: The shared patient store.
        subject_id: MIMIC-IV subject identifier.
        hadm_id: Restrict to one hospital admission.
        itemid: Restrict to one lab item (MIMIC-IV d_labitems itemid).
        hours: Restrict to results charted within this many hours of the
            admission time of the (first) matching admission.

    Returns:
        List of lab rows with itemid, charttime, value, valuenum, valueuom,
        reference range, flag, and priority.
    """
    store.ensure_loaded(subject_id)
    sql = (
        "SELECT hadm_id, itemid, charttime, value, valuenum, valueuom, "
        "ref_range_lower, ref_range_upper, flag, priority "
        "FROM labevents WHERE subject_id = ?"
    )
    params: list[Any] = [subject_id]
    if hadm_id is not None:
        sql += " AND hadm_id = ?"
        params.append(hadm_id)
    if itemid is not None:
        sql += " AND itemid = ?"
        params.append(itemid)
    if hours is not None:
        sql += (
            " AND charttime <= datetime("
            "  (SELECT MIN(a.admittime) FROM admissions a"
            "   WHERE a.subject_id = labevents.subject_id"
            "   AND (? IS NULL OR a.hadm_id = ?)),"
            "  '+' || ? || ' hours')"
        )
        params.extend([hadm_id, hadm_id, hours])
    sql += " ORDER BY charttime"
    return store.query(sql, tuple(params))


def get_vitals(
    store: PatientStore,
    subject_id: str,
    icustay_id: int | None = None,
    itemid: int | None = None,
    hours: float | None = None,
) -> list[dict[str, Any]]:
    """Return ICU charted observations (vitals, scores, device settings).

    Args:
        store: The shared patient store.
        subject_id: MIMIC-IV subject identifier.
        icustay_id: Restrict to one ICU stay (stay_id).
        itemid: Restrict to one charted item (MIMIC-IV d_items itemid,
            e.g. 220045 heart rate, 220051 diastolic BP, 220052 mean BP).
        hours: Restrict to observations charted within this many hours of
            the ICU stay intime of the (first) matching stay.

    Returns:
        List of chart rows with stay_id, itemid, charttime, value, valuenum,
        valueuom, and warning flag.
    """
    store.ensure_loaded(subject_id)
    sql = (
        "SELECT hadm_id, stay_id, itemid, charttime, value, valuenum, "
        "valueuom, warning FROM chartevents WHERE subject_id = ?"
    )
    params: list[Any] = [subject_id]
    if icustay_id is not None:
        sql += " AND stay_id = ?"
        params.append(icustay_id)
    if itemid is not None:
        sql += " AND itemid = ?"
        params.append(itemid)
    if hours is not None:
        sql += (
            " AND charttime <= datetime("
            "  (SELECT MIN(s.intime) FROM icustays s"
            "   WHERE s.subject_id = chartevents.subject_id"
            "   AND (? IS NULL OR s.stay_id = ?)),"
            "  '+' || ? || ' hours')"
        )
        params.extend([icustay_id, icustay_id, hours])
    sql += " ORDER BY charttime"
    return store.query(sql, tuple(params))


def get_medications(
    store: PatientStore,
    subject_id: str,
    hadm_id: int | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Return prescribed medications and pharmacy dispensing records.

    Args:
        store: The shared patient store.
        subject_id: MIMIC-IV subject identifier.
        hadm_id: Restrict to one hospital admission.

    Returns:
        Dict with ``prescriptions`` (drug, dose, route, start/stop times)
        and ``pharmacy`` (medication, status, frequency, route) lists.
    """
    store.ensure_loaded(subject_id)
    rx_sql = (
        "SELECT hadm_id, starttime, stoptime, drug_type, drug, "
        "prod_strength, dose_val_rx, dose_unit_rx, route "
        "FROM prescriptions WHERE subject_id = ?"
    )
    pharm_sql = (
        "SELECT hadm_id, starttime, stoptime, medication, proc_type, "
        "status, route, frequency "
        "FROM pharmacy WHERE subject_id = ?"
    )
    rx_params: list[Any] = [subject_id]
    pharm_params: list[Any] = [subject_id]
    if hadm_id is not None:
        rx_sql += " AND hadm_id = ?"
        pharm_sql += " AND hadm_id = ?"
        rx_params.append(hadm_id)
        pharm_params.append(hadm_id)
    rx_sql += " ORDER BY starttime"
    pharm_sql += " ORDER BY starttime"
    return {
        "prescriptions": store.query(rx_sql, tuple(rx_params)),
        "pharmacy": store.query(pharm_sql, tuple(pharm_params)),
    }


def get_transfers(
    store: PatientStore,
    subject_id: str,
    hadm_id: int | None = None,
) -> list[dict[str, Any]]:
    """Return the patient's unit transfer history, ordered by intime.

    Args:
        store: The shared patient store.
        subject_id: MIMIC-IV subject identifier.
        hadm_id: Restrict to one hospital admission.

    Returns:
        List of transfer rows with hadm_id, transfer_id, eventtype
        (admit/transfer/discharge), careunit, and intime/outtime.
    """
    store.ensure_loaded(subject_id)
    sql = (
        "SELECT hadm_id, transfer_id, eventtype, careunit, intime, outtime "
        "FROM transfers WHERE subject_id = ?"
    )
    params: list[Any] = [subject_id]
    if hadm_id is not None:
        sql += " AND hadm_id = ?"
        params.append(hadm_id)
    sql += " ORDER BY intime"
    return store.query(sql, tuple(params))


def get_fluids_procedures(
    store: PatientStore,
    subject_id: str,
    hadm_id: int | None = None,
    hours: float | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Return ICU fluid inputs (infusions) and procedure events.

    Args:
        store: The shared patient store.
        subject_id: MIMIC-IV subject identifier.
        hadm_id: Restrict to one hospital admission.
        hours: Restrict to events started within this many hours of the ICU
            stay intime of the (first) matching stay.

    Returns:
        Dict with ``inputevents`` (starttime, endtime, itemid, amount,
        amountuom, rate, rateuom, ordercategoryname) and ``procedureevents``
        (starttime, endtime, itemid, value, valueuom,
        ordercategorydescription) lists.
    """
    store.ensure_loaded(subject_id)
    inf_sql = (
        "SELECT hadm_id, stay_id, starttime, endtime, itemid, amount, "
        "amountuom, rate, rateuom, ordercategoryname "
        "FROM inputevents WHERE subject_id = ?"
    )
    proc_sql = (
        "SELECT hadm_id, stay_id, starttime, endtime, itemid, value, "
        "valueuom, ordercategorydescription "
        "FROM procedureevents WHERE subject_id = ?"
    )
    inf_params: list[Any] = [subject_id]
    proc_params: list[Any] = [subject_id]
    if hadm_id is not None:
        inf_sql += " AND hadm_id = ?"
        proc_sql += " AND hadm_id = ?"
        inf_params.append(hadm_id)
        proc_params.append(hadm_id)
    if hours is not None:
        hours_clause = (
            " AND starttime <= datetime("
            "  (SELECT MIN(s.intime) FROM icustays s"
            "   WHERE s.subject_id = {table}.subject_id"
            "   AND (? IS NULL OR s.stay_id = ?)),"
            "  '+' || ? || ' hours')"
        )
        inf_sql += hours_clause.format(table="inputevents")
        proc_sql += hours_clause.format(table="procedureevents")
        inf_params.extend([hadm_id, hadm_id, hours])
        proc_params.extend([hadm_id, hadm_id, hours])
    inf_sql += " ORDER BY starttime"
    proc_sql += " ORDER BY starttime"
    return {
        "inputevents": store.query(inf_sql, tuple(inf_params)),
        "procedureevents": store.query(proc_sql, tuple(proc_params)),
    }


def get_item_dictionary(
    store: PatientStore,
    dict_dir: str | Path,
    itemids: list[int] | None = None,
    search: str | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Look up itemid -> label mappings from the MIMIC-IV dictionaries.

    Args:
        store: The shared patient store (dictionaries are loaded into it).
        dict_dir: Directory containing ``d_items.csv`` and
            ``d_labitems.csv``.
        itemids: Restrict to these itemids (applies to both dictionaries).
        search: Case-insensitive substring filter on the item label, to find
            itemids by name.

    Returns:
        Dict with ``chart_items`` (d_items: itemid, label, category,
        unitname) and ``lab_items`` (d_labitems: itemid, label, fluid,
        category) lists.
    """
    store.ensure_dict_loaded(dict_dir)
    result: dict[str, list[dict[str, Any]]] = {}
    for key, table, columns in (
        ("chart_items", "d_items", "itemid, label, category, unitname"),
        ("lab_items", "d_labitems", "itemid, label, fluid, category"),
    ):
        sql = f"SELECT {columns} FROM {table} WHERE 1 = 1"
        params: list[Any] = []
        if itemids:
            sql += f" AND itemid IN ({', '.join('?' * len(itemids))})"
            params.extend(itemids)
        if search:
            sql += " AND LOWER(label) LIKE ?"
            params.append(f"%{search.lower()}%")
        sql += " ORDER BY itemid"
        result[key] = store.query(sql, tuple(params))
    return result


def get_diagnoses_procedures(
    store: PatientStore,
    subject_id: str,
    hadm_id: int | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Return ICD-coded diagnoses and procedures for the patient.

    Args:
        store: The shared patient store.
        subject_id: MIMIC-IV subject identifier.
        hadm_id: Restrict to one hospital admission.

    Returns:
        Dict with ``diagnoses`` (seq_num, icd_code, icd_version) and
        ``procedures`` (seq_num, chartdate, icd_code, icd_version) lists.
        Codes are raw ICD-9/ICD-10 codes; join against MIMIC-IV
        d_icd_diagnoses/d_icd_procedures for titles.
    """
    store.ensure_loaded(subject_id)
    diag_sql = (
        "SELECT hadm_id, seq_num, icd_code, icd_version "
        "FROM diagnoses_icd WHERE subject_id = ?"
    )
    proc_sql = (
        "SELECT hadm_id, seq_num, chartdate, icd_code, icd_version "
        "FROM procedures_icd WHERE subject_id = ?"
    )
    diag_params: list[Any] = [subject_id]
    proc_params: list[Any] = [subject_id]
    if hadm_id is not None:
        diag_sql += " AND hadm_id = ?"
        proc_sql += " AND hadm_id = ?"
        diag_params.append(hadm_id)
        proc_params.append(hadm_id)
    diag_sql += " ORDER BY hadm_id, seq_num"
    proc_sql += " ORDER BY hadm_id, seq_num"
    return {
        "diagnoses": store.query(diag_sql, tuple(diag_params)),
        "procedures": store.query(proc_sql, tuple(proc_params)),
    }
