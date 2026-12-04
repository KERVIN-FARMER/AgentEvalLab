"""Shared pytest fixtures: a minimal synthetic MIMIC-IV-style dataset."""

from __future__ import annotations

from pathlib import Path

import pytest

# Two synthetic subjects with tiny but realistic CSV contents.
_PATIENTS_CSV = """\
subject_id,gender,anchor_age,anchor_year,anchor_year_group,dod
{sid},F,63,2137,2014 - 2016,
"""

_ADMISSIONS_CSV = """\
subject_id,hadm_id,admittime,dischtime,deathtime,admission_type,admit_provider_id,admission_location,discharge_location,insurance,language,marital_status,race,edregtime,edouttime,hospital_expire_flag
{sid},{hadm},2137-08-10 11:00:00,2137-08-15 13:25:00,,ELECTIVE,P76K54,PHYSICIAN REFERRAL,HOME,Medicaid,?,MARRIED,HISPANIC/LATINO,,,0
"""

_LABEVENTS_CSV = """\
labevent_id,subject_id,hadm_id,specimen_id,itemid,order_provider_id,charttime,storetime,value,valuenum,valueuom,ref_range_lower,ref_range_upper,flag,priority,comments
1,{sid},{hadm},100,50970,,2137-08-10 12:00:00,2137-08-10 13:00:00,2.7,2.7,mg/dL,2.7,4.5,,STAT,
2,{sid},{hadm},100,50970,,2137-08-14 06:00:00,2137-08-14 08:00:00,4.4,4.4,mg/dL,2.7,4.5,,ROUTINE,
3,{sid},{hadm},101,50882,,2137-08-10 12:00:00,2137-08-10 13:00:00,25,25,mEq/L,22,32,,STAT,
"""

_CHARTEVENTS_CSV = """\
subject_id,hadm_id,stay_id,caregiver_id,charttime,storetime,itemid,value,valuenum,valueuom,warning
{sid},{hadm},{stay},1,2137-08-10 17:00:00,2137-08-10 17:00:00,220045,80,80,bpm,0
{sid},{hadm},{stay},1,2137-08-11 05:00:00,2137-08-11 05:00:00,220045,90,90,bpm,0
{sid},{hadm},{stay},1,2137-08-15 05:00:00,2137-08-15 05:00:00,220051,64,64,mmHg,0
"""

_ICUSTAYS_CSV = """\
subject_id,hadm_id,stay_id,first_careunit,last_careunit,intime,outtime,los
{sid},{hadm},{stay},CVICU,CVICU,2137-08-10 16:23:10,2137-08-11 13:56:56,0.9
"""

_PRESCRIPTIONS_CSV = """\
subject_id,hadm_id,pharmacy_id,poe_id,poe_seq,order_provider_id,starttime,stoptime,drug_type,drug,formulary_drug_cd,gsn,ndc,prod_strength,form_rx,dose_val_rx,dose_unit_rx,form_val_disp,form_unit_disp,doses_per_24_hrs,route
{sid},{hadm},200,{sid}-1,1,P10,2137-08-11 14:00:00,2137-08-13 07:00:00,MAIN,Insulin,INRHI,001723,00002821501,100 Units,,10,UNIT,0,mL,,SC
"""

_PHARMACY_CSV = """\
subject_id,hadm_id,pharmacy_id,poe_id,starttime,stoptime,medication,proc_type,status,entertime,verifiedtime,route,frequency,disp_sched,infusion_type,sliding_scale,lockout_interval,basal_rate,one_hr_max,doses_per_24_hrs,duration,duration_interval,expiration_value,expiration_unit,expirationdate,dispensation,fill_quantity
{sid},{hadm},300,{sid}-2,2137-08-10 20:00:00,2137-08-11 13:00:00,Ranitidine,Unit Dose,Discontinued,2137-08-10 17:37:53,2137-08-10 17:37:53,PO/NG,BID,"08, 20",,,,,,2,,Ongoing,36,Hours,,Omnicell,
"""

_DIAGNOSES_CSV = """\
subject_id,hadm_id,seq_num,icd_code,icd_version
{sid},{hadm},1,25000,9
{sid},{hadm},2,4019,9
"""

_PROCEDURES_CSV = """\
subject_id,hadm_id,seq_num,chartdate,icd_code,icd_version
{sid},{hadm},1,2137-08-11,3989,9
"""

_TRANSFERS_CSV = """\
subject_id,hadm_id,transfer_id,eventtype,careunit,intime,outtime
{sid},{hadm},9001,admit,Emergency Room,2137-08-10 05:32:24,2137-08-10 16:23:10
{sid},{hadm},9002,transfer,Cardiac Vascular Intensive Care Unit (CVICU),2137-08-10 16:23:10,2137-08-15 13:00:00
{sid},{hadm},9003,discharge,Med/Surg,2137-08-15 13:00:00,2137-08-15 13:25:00
"""

_INPUTEVENTS_CSV = """\
subject_id,hadm_id,stay_id,starttime,endtime,itemid,amount,amountuom,rate,rateuom,ordercategoryname
{sid},{hadm},{stay},2137-08-10 17:15:00,2137-08-10 17:16:00,226361,1300,ml,,,16-Pre Admission/Non-ICU
{sid},{hadm},{stay},2137-08-12 20:00:00,2137-08-12 21:00:00,225158,500,ml,100,ml/Hr,02-IV Fluids
"""

_PROCEDUREEVENTS_CSV = """\
subject_id,hadm_id,stay_id,starttime,endtime,itemid,value,valueuom,ordercategorydescription
{sid},{hadm},{stay},2137-08-10 16:30:00,2137-08-11 13:56:00,225752,1286,min,ContinuousProcess
"""

_D_ITEMS_CSV = """\
itemid,label,category,unitname
220045,Heart Rate,Routine Vital Signs,bpm
220050,Arterial BP Systolic,Routine Vital Signs,mmHg
225166,Potassium Chloride,Medications,mEq
"""

_D_LABITEMS_CSV = """\
itemid,label,fluid,category
50882,Bicarbonate,Blood,Chemistry
50912,Creatinine,Blood,Chemistry
50970,Phosphate,Blood,Chemistry
"""

_HOSP_TABLES = {
    "patients.csv": _PATIENTS_CSV,
    "admissions.csv": _ADMISSIONS_CSV,
    "labevents.csv": _LABEVENTS_CSV,
    "prescriptions.csv": _PRESCRIPTIONS_CSV,
    "pharmacy.csv": _PHARMACY_CSV,
    "diagnoses_icd.csv": _DIAGNOSES_CSV,
    "procedures_icd.csv": _PROCEDURES_CSV,
    "transfers.csv": _TRANSFERS_CSV,
}

_ICU_TABLES = {
    "chartevents.csv": _CHARTEVENTS_CSV,
    "icustays.csv": _ICUSTAYS_CSV,
    "inputevents.csv": _INPUTEVENTS_CSV,
    "procedureevents.csv": _PROCEDUREEVENTS_CSV,
}

SUBJECT_A = "10000001"
SUBJECT_B = "10000002"
HADM_A = 24159665
STAY_A = 38329661


def _write_subject(root: Path, sid: str, hadm: int, stay: int) -> None:
    hosp = root / sid / "hosp"
    icu = root / sid / "icu"
    hosp.mkdir(parents=True)
    icu.mkdir(parents=True)
    for name, template in _HOSP_TABLES.items():
        (hosp / name).write_text(template.format(sid=sid, hadm=hadm, stay=stay))
    for name, template in _ICU_TABLES.items():
        (icu / name).write_text(template.format(sid=sid, hadm=hadm, stay=stay))


@pytest.fixture()
def data_dir(tmp_path: Path) -> Path:
    """Build a two-subject synthetic dataset under a temp directory."""
    _write_subject(tmp_path, SUBJECT_A, HADM_A, STAY_A)
    _write_subject(tmp_path, SUBJECT_B, HADM_A + 1, STAY_A + 1)
    return tmp_path


@pytest.fixture()
def store(data_dir: Path):
    """A PatientStore over the synthetic dataset (in-memory SQLite)."""
    from medharnessbench.store import PatientStore

    patient_store = PatientStore(data_dir)
    yield patient_store
    patient_store.close()


@pytest.fixture()
def dict_dir(tmp_path: Path) -> Path:
    """Build a minimal MIMIC-IV ``_dict`` directory with dictionary CSVs."""
    dict_root = tmp_path / "_dict"
    dict_root.mkdir()
    (dict_root / "d_items.csv").write_text(_D_ITEMS_CSV)
    (dict_root / "d_labitems.csv").write_text(_D_LABITEMS_CSV)
    return dict_root
