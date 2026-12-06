"""The fault-injection harness must never count an incomplete verification as a detection."""
import importlib.util
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] / "scripts"
spec = importlib.util.spec_from_file_location("fault_injection", HERE / "fault_injection.py")
fi = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fi)


def _fresh(tmp_path):
    base = tmp_path / "base"; fi.build(base)
    return base, fi.sha(base / "dataset_manifest.csv")


def test_clean_controls(tmp_path):
    base, ref = _fresh(tmp_path)
    assert fi.run_verifier(base, ref)[0] == "PASS"
    assert fi.run_verifier(base, None)[0] == "INCOMPLETE"   # reference check cannot run
    assert fi.run_verifier(base, "0" * 64)[0] == "FAIL"


def test_missing_summary_is_incomplete_not_detected(tmp_path):
    base, ref = _fresh(tmp_path)
    w = tmp_path / "w"; shutil.copytree(base, w)
    fi.f_delete_summary(w)
    outcome, code, failed, not_run = fi.run_verifier(w, ref)
    assert outcome == "INCOMPLETE" and code == 3 and not failed and not_run


def test_not_run_checks_are_not_reported_as_catching(tmp_path):
    base, _ = _fresh(tmp_path)
    w = tmp_path / "w"; shutil.copytree(base, w)
    fi.f_edit_csv_value(w)
    outcome, _, failed, not_run = fi.run_verifier(w, None)
    assert outcome == "FAIL"
    assert "Manifest matches reference hash (producer-recorded)" not in failed
    assert "Manifest matches reference hash (producer-recorded)" in not_run


def test_heldout_mutations_are_reproducible():
    assert fi.heldout_mutations(5, 1) == fi.heldout_mutations(5, 1)
