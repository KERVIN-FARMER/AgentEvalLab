"""Unit tests for medharnessbench.store.PatientStore."""

from __future__ import annotations

import pytest
from conftest import HADM_A, SUBJECT_A, SUBJECT_B

from medharnessbench.store import PatientStore


class TestListSubjects:
    def test_lists_all_subject_directories(self, store: PatientStore) -> None:
        assert store.list_subjects() == [SUBJECT_A, SUBJECT_B]

    def test_ignores_non_digit_directories(self, store: PatientStore) -> None:
        (store.data_dir / "notes").mkdir()
        assert store.list_subjects() == [SUBJECT_A, SUBJECT_B]

    def test_missing_data_dir_raises(self, tmp_path) -> None:
        with pytest.raises(FileNotFoundError):
            PatientStore(tmp_path / "nope")


class TestEnsureLoaded:
    def test_loads_all_tables_for_subject(self, store: PatientStore) -> None:
        store.ensure_loaded(SUBJECT_A)
        rows = store.query("SELECT * FROM patients WHERE subject_id = ?", (SUBJECT_A,))
        assert len(rows) == 1
        assert rows[0]["gender"] == "F"

    def test_is_idempotent(self, store: PatientStore) -> None:
        store.ensure_loaded(SUBJECT_A)
        store.ensure_loaded(SUBJECT_A)
        rows = store.query("SELECT * FROM patients WHERE subject_id = ?", (SUBJECT_A,))
        assert len(rows) == 1

    def test_unknown_subject_raises_key_error(self, store: PatientStore) -> None:
        with pytest.raises(KeyError, match="Unknown subject_id"):
            store.ensure_loaded("99999999")

    def test_multiple_subjects_coexist(self, store: PatientStore) -> None:
        store.ensure_loaded(SUBJECT_A)
        store.ensure_loaded(SUBJECT_B)
        total = store.query("SELECT COUNT(*) AS n FROM patients")
        assert total[0]["n"] == 2
        assert store.loaded_subjects == {SUBJECT_A, SUBJECT_B}


class TestFileBackedRecovery:
    def test_reopen_recovers_loaded_state(self, data_dir, tmp_path) -> None:
        db = tmp_path / "cache.db"
        first = PatientStore(data_dir, db_path=db)
        first.ensure_loaded(SUBJECT_A)
        first.close()

        second = PatientStore(data_dir, db_path=db)
        assert SUBJECT_A in second.loaded_subjects
        # Re-ensuring must not duplicate rows.
        second.ensure_loaded(SUBJECT_A)
        rows = second.query("SELECT * FROM patients WHERE subject_id = ?", (SUBJECT_A,))
        assert len(rows) == 1
        second.close()


class TestQuery:
    def test_null_becomes_none(self, store: PatientStore) -> None:
        store.ensure_loaded(SUBJECT_A)
        rows = store.query(
            "SELECT dod FROM patients WHERE subject_id = ?", (SUBJECT_A,)
        )
        assert rows[0]["dod"] is None

    def test_params_are_bound(self, store: PatientStore) -> None:
        store.ensure_loaded(SUBJECT_A)
        rows = store.query(
            "SELECT hadm_id FROM admissions WHERE subject_id = ?", (SUBJECT_A,)
        )
        assert rows[0]["hadm_id"] == HADM_A
