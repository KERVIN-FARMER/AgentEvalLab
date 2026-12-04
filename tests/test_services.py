"""Unit tests for medharnessbench.services query functions."""

from __future__ import annotations

import pytest
from conftest import HADM_A, STAY_A, SUBJECT_A, SUBJECT_B

from medharnessbench import services
from medharnessbench.store import PatientStore


class TestGetDemographics:
    def test_returns_patient_and_admissions(self, store: PatientStore) -> None:
        result = services.get_demographics(store, SUBJECT_A)
        assert result["patient"]["subject_id"] == int(SUBJECT_A)
        assert result["patient"]["gender"] == "F"
        assert len(result["admissions"]) == 1
        assert result["admissions"][0]["hadm_id"] == HADM_A
        assert result["admissions"][0]["insurance"] == "Medicaid"

    def test_unknown_subject_raises(self, store: PatientStore) -> None:
        with pytest.raises(KeyError):
            services.get_demographics(store, "99999999")


class TestGetLabs:
    def test_returns_all_labs_ordered(self, store: PatientStore) -> None:
        labs = services.get_labs(store, SUBJECT_A)
        assert len(labs) == 3
        charttimes = [row["charttime"] for row in labs]
        assert charttimes == sorted(charttimes)

    def test_filter_by_itemid(self, store: PatientStore) -> None:
        labs = services.get_labs(store, SUBJECT_A, itemid=50970)
        assert len(labs) == 2
        assert all(row["itemid"] == 50970 for row in labs)

    def test_filter_by_hours_window(self, store: PatientStore) -> None:
        # Admission at 11:00 on 08-10; the 4.4 result is ~91h later.
        labs = services.get_labs(store, SUBJECT_A, itemid=50970, hours=72)
        assert len(labs) == 1
        assert labs[0]["valuenum"] == 2.7

    def test_filter_by_hadm_id_excludes_others(self, store: PatientStore) -> None:
        store.ensure_loaded(SUBJECT_B)
        labs = services.get_labs(store, SUBJECT_B, hadm_id=HADM_A)
        assert labs == []

    def test_empty_result_is_valid(self, store: PatientStore) -> None:
        assert services.get_labs(store, SUBJECT_A, itemid=1) == []


class TestGetVitals:
    def test_returns_all_chartevents(self, store: PatientStore) -> None:
        vitals = services.get_vitals(store, SUBJECT_A)
        assert len(vitals) == 3

    def test_filter_by_itemid(self, store: PatientStore) -> None:
        vitals = services.get_vitals(store, SUBJECT_A, itemid=220045)
        assert len(vitals) == 2
        assert all(row["itemid"] == 220045 for row in vitals)

    def test_filter_by_hours_window(self, store: PatientStore) -> None:
        # ICU intime 2137-08-10 16:23; only the 17:00 HR is within 24h
        # of intime among itemid 220045 rows (second is 36h later... check:
        # 08-11 05:00 is ~12.6h after intime, so both within 24h).
        vitals = services.get_vitals(store, SUBJECT_A, hours=24)
        assert all("2137-08-1" in row["charttime"] for row in vitals)
        assert len(vitals) == 2  # both HR rows; the 08-15 BP row excluded

    def test_filter_by_icustay(self, store: PatientStore) -> None:
        vitals = services.get_vitals(store, SUBJECT_A, icustay_id=STAY_A)
        assert len(vitals) == 3
        assert services.get_vitals(store, SUBJECT_A, icustay_id=STAY_A + 99) == []


class TestGetMedications:
    def test_returns_prescriptions_and_pharmacy(self, store: PatientStore) -> None:
        meds = services.get_medications(store, SUBJECT_A)
        assert len(meds["prescriptions"]) == 1
        assert meds["prescriptions"][0]["drug"] == "Insulin"
        assert len(meds["pharmacy"]) == 1
        assert meds["pharmacy"][0]["medication"] == "Ranitidine"

    def test_filter_by_hadm_id(self, store: PatientStore) -> None:
        meds = services.get_medications(store, SUBJECT_A, hadm_id=HADM_A + 99)
        assert meds == {"prescriptions": [], "pharmacy": []}


class TestGetDiagnosesProcedures:
    def test_returns_both_lists(self, store: PatientStore) -> None:
        result = services.get_diagnoses_procedures(store, SUBJECT_A)
        assert [d["icd_code"] for d in result["diagnoses"]] == ["25000", "4019"]
        assert len(result["procedures"]) == 1
        assert result["procedures"][0]["icd_code"] == "3989"

    def test_filter_by_hadm_id(self, store: PatientStore) -> None:
        result = services.get_diagnoses_procedures(
            store, SUBJECT_A, hadm_id=HADM_A + 99
        )
        assert result == {"diagnoses": [], "procedures": []}


class TestGetTransfers:
    def test_returns_transfers_ordered_by_intime(self, store: PatientStore) -> None:
        transfers = services.get_transfers(store, SUBJECT_A)
        assert len(transfers) == 3
        intimes = [row["intime"] for row in transfers]
        assert intimes == sorted(intimes)
        assert transfers[0]["eventtype"] == "admit"
        assert transfers[1]["eventtype"] == "transfer"
        assert (
            transfers[1]["careunit"] == "Cardiac Vascular Intensive Care Unit (CVICU)"
        )

    def test_filter_by_hadm_id_excludes_others(self, store: PatientStore) -> None:
        store.ensure_loaded(SUBJECT_B)
        assert services.get_transfers(store, SUBJECT_B, hadm_id=HADM_A) == []

    def test_unknown_subject_raises(self, store: PatientStore) -> None:
        with pytest.raises(KeyError):
            services.get_transfers(store, "99999999")


class TestGetFluidsProcedures:
    def test_returns_both_lists(self, store: PatientStore) -> None:
        result = services.get_fluids_procedures(store, SUBJECT_A)
        assert len(result["inputevents"]) == 2
        infusion = result["inputevents"][0]
        assert infusion["itemid"] == 226361
        assert infusion["amountuom"] == "ml"
        assert "ordercategoryname" in infusion
        assert len(result["procedureevents"]) == 1
        procedure = result["procedureevents"][0]
        assert procedure["ordercategorydescription"] == "ContinuousProcess"

    def test_hours_window_relative_to_icu_intime(self, store: PatientStore) -> None:
        # ICU intime 08-10 16:23; the 08-12 infusion is beyond the 24h window.
        result = services.get_fluids_procedures(store, SUBJECT_A, hours=24)
        assert [row["itemid"] for row in result["inputevents"]] == [226361]
        assert len(result["procedureevents"]) == 1

    def test_filter_by_hadm_id_excludes_others(self, store: PatientStore) -> None:
        store.ensure_loaded(SUBJECT_B)
        result = services.get_fluids_procedures(store, SUBJECT_B, hadm_id=HADM_A)
        assert result == {"inputevents": [], "procedureevents": []}


class TestGetItemDictionary:
    def test_returns_both_dictionaries(self, store: PatientStore, dict_dir) -> None:
        result = services.get_item_dictionary(store, dict_dir)
        assert {row["label"] for row in result["chart_items"]} >= {"Heart Rate"}
        assert {row["label"] for row in result["lab_items"]} >= {"Creatinine"}

    def test_filter_by_itemids(self, store: PatientStore, dict_dir) -> None:
        result = services.get_item_dictionary(store, dict_dir, itemids=[220045, 50912])
        assert [row["label"] for row in result["chart_items"]] == ["Heart Rate"]
        assert [row["label"] for row in result["lab_items"]] == ["Creatinine"]

    def test_search_is_case_insensitive_substring(
        self, store: PatientStore, dict_dir
    ) -> None:
        result = services.get_item_dictionary(store, dict_dir, search="HEART")
        assert [row["label"] for row in result["chart_items"]] == ["Heart Rate"]
        assert result["lab_items"] == []

    def test_search_no_match_is_empty(self, store: PatientStore, dict_dir) -> None:
        result = services.get_item_dictionary(store, dict_dir, search="zzz")
        assert result == {"chart_items": [], "lab_items": []}

    def test_missing_dict_dir_raises(self, store: PatientStore, tmp_path) -> None:
        with pytest.raises(FileNotFoundError):
            services.get_item_dictionary(store, tmp_path / "nope")
