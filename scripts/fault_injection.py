"""Fault-injection evaluation of the provenance verifier.

Builds a small valid dataset, injects one fault at a time, and records
whether ``verify_dataset.py`` detects it and which check caught it. Each
fault is applied to a fresh copy, so results are independent.

Outcomes are kept apart: PASS (exit 0), FAIL (exit 1), INCOMPLETE (exit 3,
a required check could not run) and ERROR (exit 2). Only FAIL counts as a
detection. Every case is verified twice: without and with the producer-
recorded reference hash of the clean manifest. Clean controls are included.
The eleven known faults are the failures that shaped the hardened checks
(in-sample); the held-out set is randomised single-field mutations that were
not used to design the checks.

Usage::

    python scripts/fault_injection.py

Dataset-level faults only. Code-level faults (global RNG call, unrecorded
configuration change) are covered by ``scripts/fault_injection_code.py``.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import shutil
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("verify_dataset", HERE / "verify_dataset.py")
vd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vd)

CELLS = [("G1", "A"), ("G1", "B"), ("G2", "A"), ("G2", "B")]
REPS = 3


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write_csv(path, header, rows):
    with Path(path).open("w", newline="") as fh:
        w = csv.writer(fh); w.writerow(header); w.writerows(rows)


def read_rows(path):
    return list(csv.DictReader(Path(path).open()))


def build(root: Path):
    man, att = [], []
    seed = 0
    for gi, (g, s) in enumerate(CELLS):
        for rep in range(1, REPS + 1):
            seed = gi * 1000 + rep
            rid = f"{g}_{s}_{rep:03d}"
            d = root / "runs" / g; d.mkdir(parents=True, exist_ok=True)
            c, j = d / f"{rid}.csv", d / f"{rid}.json"
            c.write_text("timestep,gini_raw,run_id,random_seed\n" +
                         "".join(f"{t},{0.5 + seed / 1e5 + t / 1e4},{rid},{seed}\n" for t in range(1, 6)))
            j.write_text(json.dumps({"run_id": rid, "random_seed": seed,
                                     "scenario_params": {"regeneration_rate": 0.05}}))
            man.append([rid, g, s, seed, 50, False, "", f"runs/{g}/{rid}.csv", c.stat().st_size, 5,
                        sha(c), f"runs/{g}/{rid}.json", sha(j)])
            att.append([rid, g, s, rep, seed, 1, "CONVERGED"])
    write_csv(root / "dataset_manifest.csv",
              ["run_id", "governance_condition", "scenario", "random_seed", "n_agents",
               "collapse_occurred", "collapse_timestep", "csv_path", "csv_bytes", "csv_rows",
               "csv_sha256", "json_path", "json_sha256"], man)
    write_csv(root / "attempts_summary.csv",
              ["run_id", "governance", "scenario", "replication", "seed", "attempts_used", "final_status"], att)
    write_csv(root / "cell_attempt_summary.csv",
              ["governance", "scenario", "total_replications", "total_attempts_across_cell",
               "total_replacement_attempts_across_cell"],
              [[g, s, REPS, REPS, 0] for g, s in CELLS])


def refresh_manifest(root: Path, rid: str):
    rows = read_rows(root / "dataset_manifest.csv")
    for r in rows:
        if r["run_id"] == rid:
            r["csv_sha256"] = sha(root / r["csv_path"]); r["json_sha256"] = sha(root / r["json_path"])
            r["csv_bytes"] = (root / r["csv_path"]).stat().st_size
    write_rows(root / "dataset_manifest.csv", rows)


def write_rows(path, rows):
    with Path(path).open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


# ---------------------------------------------------------------- faults

def f_wrong_run_consistent(root):
    """Replace run G1_A_002 with a copy of G1_A_001 and make manifest hashes consistent."""
    src, dst = "G1_A_001", "G1_A_002"
    for ext in ("csv", "json"):
        shutil.copy(root / f"runs/G1/{src}.{ext}", root / f"runs/G1/{dst}.{ext}")
    refresh_manifest(root, dst)

def f_truncate_summary(root):
    p = root / "attempts_summary.csv"
    p.write_text("\n".join(p.read_text().splitlines()[:5]) + "\n")

def f_drop_run_everywhere(root):
    """Remove one run from files, manifest and attempts summary (roll-up untouched)."""
    rid = "G2_B_003"
    for ext in ("csv", "json"):
        (root / f"runs/G2/{rid}.{ext}").unlink()
    for name in ("dataset_manifest.csv", "attempts_summary.csv"):
        rows = [r for r in read_rows(root / name) if r["run_id"] != rid]
        write_rows(root / name, rows)

def f_drop_run_and_rollup(root):
    """As above, and also edit the roll-up to match (a careful silent drop)."""
    f_drop_run_everywhere(root)
    rows = read_rows(root / "cell_attempt_summary.csv")
    for r in rows:
        if (r["governance"], r["scenario"]) == ("G2", "B"):
            r["total_replications"] = str(REPS - 1); r["total_attempts_across_cell"] = str(REPS - 1)
    write_rows(root / "cell_attempt_summary.csv", rows)

def f_edit_csv_value(root):
    p = root / "runs/G1/G1_A_001.csv"
    p.write_text(p.read_text().replace("0.5", "0.6", 1))

def f_edit_csv_and_manifest(root):
    f_edit_csv_value(root); refresh_manifest(root, "G1_A_001")

def f_config_changed_unrecorded(root):
    """Sidecar claims one regeneration rate; the run actually used another.
    Simulated by editing the sidecar after the fact and refreshing the manifest."""
    p = root / "runs/G1/G1_A_001.json"
    m = json.loads(p.read_text()); m["scenario_params"]["regeneration_rate"] = 0.08
    p.write_text(json.dumps(m)); refresh_manifest(root, "G1_A_001")

def f_wrong_replacement_seed(root):
    p = root / "runs/G1/G1_A_001.json"
    m = json.loads(p.read_text()); m["random_seed"] = 1001
    p.write_text(json.dumps(m)); refresh_manifest(root, "G1_A_001")

def f_seed_collision(root):
    rows = read_rows(root / "attempts_summary.csv"); rows[1]["seed"] = rows[0]["seed"]
    write_rows(root / "attempts_summary.csv", rows)

def f_delete_summary(root):
    (root / "attempts_summary.csv").unlink()

def f_sidecar_runid_swapped(root):
    """Sidecar of G1_A_003 claims to be G1_A_001 (copy-paste error)."""
    p = root / "runs/G1/G1_A_003.json"
    m = json.loads(p.read_text()); m["run_id"] = "G1_A_001"; m["random_seed"] = 1
    p.write_text(json.dumps(m)); refresh_manifest(root, "G1_A_003")

FAULTS = [
    ("Run file internally consistent but wrong (copied from another run, manifest refreshed)", f_wrong_run_consistent),
    ("Batch summary truncated", f_truncate_summary),
    ("Run dropped silently (files, manifest, summary; roll-up untouched)", f_drop_run_everywhere),
    ("Run dropped silently (roll-up edited to match)", f_drop_run_and_rollup),
    ("CSV value edited, manifest not refreshed", f_edit_csv_value),
    ("CSV value edited, manifest refreshed (only detectable with the reference manifest hash)", f_edit_csv_and_manifest),
    ("Configuration value changed without recording (sidecar edited, manifest refreshed)", f_config_changed_unrecorded),
    ("Replacement seed in sidecar differs from the summary", f_wrong_replacement_seed),
    ("Two runs share a seed", f_seed_collision),
    ("attempts_summary.csv deleted", f_delete_summary),
    ("Sidecar run_id and seed copied from another run", f_sidecar_runid_swapped),
]


OUTCOME = {0: "PASS", 1: "FAIL", 2: "ERROR", 3: "INCOMPLETE"}


def run_verifier(root: Path, anchor=None):
    """Run the verifier once. Returns (outcome, exit_code, failed_checks, not_run_checks).

    Only checks that ran and FAILED are reported as catching a fault. A check that
    could not run (NOT RUN) is listed separately and never counted as a detection.
    """
    import sys
    argv = sys.argv
    sys.argv = ["verify", "--data_dir", str(root), "--expected_per_cell", str(REPS)] + \
        (["--manifest_sha256", anchor] if anchor else [])
    buf = io.StringIO()
    try:
        with redirect_stdout(buf):
            code = vd.main()
    finally:
        sys.argv = argv
    out = buf.getvalue()
    failed = [ln.split("]", 1)[1].strip() for ln in out.splitlines() if ln.startswith("[FAIL")]
    not_run = [ln.split("]", 1)[1].strip() for ln in out.splitlines() if ln.startswith("[NOT RUN")]
    return OUTCOME.get(code, f"EXIT {code}"), code, failed, not_run


# ---------------------------------------------------------------- held-out mutations
# Random single-field mutations that were NOT used to design the hardened checks.
# Each picks a record type, a row and a field at random (seeded), changes the value
# to a different one, and, for files covered by the manifest, refreshes the manifest
# hash in half of the cases (a careful forger) and leaves it stale in the other half.

def _mutate_value(v: str, rng) -> str:
    try:
        x = float(v)
        y = float(x + (1 if x == int(x) else 0.013) * (1 + int(rng.integers(0, 5))))
        return str(int(y)) if v.strip().lstrip("-").isdigit() else repr(y)
    except ValueError:
        return (v + "_x") if v else "x"


def heldout_mutations(n: int, seed: int):
    import numpy as np
    rng = np.random.default_rng(seed)
    muts = []
    kinds = ["run_csv_cell", "sidecar_field", "attempts_field", "rollup_field",
             "run_csv_drop_row", "run_csv_dup_row"]
    for k in range(n):
        kind = kinds[rng.integers(0, len(kinds))]
        g, s = CELLS[rng.integers(0, len(CELLS))]
        rep = int(rng.integers(1, REPS + 1))
        rid = f"{g}_{s}_{rep:03d}"
        refresh = bool(rng.integers(0, 2))
        pick = int(rng.integers(0, 10_000))
        muts.append((k + 1, kind, rid, refresh, pick, int(rng.integers(0, 2**31))))
    return muts


def apply_mutation(root: Path, m):
    import numpy as np
    _, kind, rid, refresh, pick, sub = m
    rng = np.random.default_rng(sub)
    g = rid.split("_")[0]
    desc = ""
    if kind.startswith("run_csv"):
        p = root / f"runs/{g}/{rid}.csv"
        lines = p.read_text().splitlines()
        hdr, body = lines[0], lines[1:]
        i = pick % len(body)
        if kind == "run_csv_cell":
            cols = body[i].split(","); j = pick % len(cols)
            cols[j] = _mutate_value(cols[j], rng); body[i] = ",".join(cols)
            desc = f"{rid}.csv row {i + 1} column '{hdr.split(',')[j]}' changed"
        elif kind == "run_csv_drop_row":
            del body[i]; desc = f"{rid}.csv row {i + 1} deleted"
        else:
            body.insert(i, body[i]); desc = f"{rid}.csv row {i + 1} duplicated"
        p.write_text("\n".join([hdr] + body) + "\n")
    elif kind == "sidecar_field":
        p = root / f"runs/{g}/{rid}.json"
        meta = json.loads(p.read_text())
        keys = ["run_id", "random_seed", "scenario_params.regeneration_rate"]
        key = keys[pick % len(keys)]
        if key.startswith("scenario_params"):
            meta["scenario_params"]["regeneration_rate"] = float(_mutate_value(str(meta["scenario_params"]["regeneration_rate"]), rng))
        else:
            meta[key] = type(meta[key])(_mutate_value(str(meta[key]), rng))
        p.write_text(json.dumps(meta)); desc = f"{rid}.json field '{key}' changed"
    else:
        name = "attempts_summary.csv" if kind == "attempts_field" else "cell_attempt_summary.csv"
        rows = read_rows(root / name)
        r = rows[pick % len(rows)]; cols = list(r.keys()); c = cols[(pick // 7) % len(cols)]
        r[c] = _mutate_value(r[c], rng); write_rows(root / name, rows)
        desc = f"{name} row {pick % len(rows) + 1} field '{c}' changed"
        refresh = False  # these records are not covered by the manifest
    if refresh and kind in ("run_csv_cell", "run_csv_drop_row", "run_csv_dup_row", "sidecar_field"):
        refresh_manifest(root, rid); desc += "; manifest hash refreshed"
    elif kind not in ("attempts_field", "rollup_field"):
        desc += "; manifest left stale"
    return desc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/fault_matrix.csv")
    ap.add_argument("--heldout_out", default="docs/fault_matrix_heldout.csv")
    ap.add_argument("--heldout_n", type=int, default=100)
    ap.add_argument("--heldout_seed", type=int, default=20261206)
    args = ap.parse_args()
    results, held = [], []
    with tempfile.TemporaryDirectory() as t:
        base = Path(t) / "base"; build(base)
        anchor = sha(base / "dataset_manifest.csv")   # producer-recorded reference hash

        def evaluate(label, fn, kind):
            w = Path(t) / "work"
            if w.exists(): shutil.rmtree(w)
            shutil.copytree(base, w)
            desc = fn(w) if fn else ""
            o1, c1, f1, n1 = run_verifier(w, None)
            o2, c2, f2, n2 = run_verifier(w, anchor)
            return {"case": label, "type": kind, "detail": desc or "",
                    "without_ref_hash": o1, "with_ref_hash": o2,
                    "failed_checks_without": "; ".join(f1) or "-",
                    "failed_checks_with": "; ".join(f2) or "-",
                    "not_run_without": "; ".join(n1) or "-",
                    "not_run_with": "; ".join(n2) or "-"}

        # Clean controls (no fault): with and without the reference hash, and with a wrong hash.
        results.append(evaluate("Clean dataset (control)", None, "control"))
        w = Path(t) / "work"; shutil.rmtree(w); shutil.copytree(base, w)
        o, c, f, n = run_verifier(w, "0" * 64)
        results.append({"case": "Clean dataset, wrong reference hash (control)", "type": "control", "detail": "",
                        "without_ref_hash": "n/a", "with_ref_hash": o,
                        "failed_checks_without": "-", "failed_checks_with": "; ".join(f) or "-",
                        "not_run_without": "-", "not_run_with": "; ".join(n) or "-"})
        for name, fn in FAULTS:
            results.append(evaluate(name, fn, "known fault"))
        # Draw from a seeded pool and keep only mutations whose effect (file, record, field, manifest
        # handling) has not been drawn before, so that the held-out set has args.heldout_n distinct faults.
        seen = set()
        for m in heldout_mutations(args.heldout_n * 5, args.heldout_seed):
            if len(held) == args.heldout_n:
                break
            r = evaluate(f"H{len(held) + 1:03d}", lambda w, m=m: apply_mutation(w, m), "held-out mutation")
            if r["detail"] in seen:
                continue
            seen.add(r["detail"]); held.append(r)
    write_rows(Path(args.out), results)
    write_rows(Path(args.heldout_out), held)

    def tally(rows, col):
        out = {}
        for r in rows: out[r[col]] = out.get(r[col], 0) + 1
        return ", ".join(f"{k} {v}" for k, v in sorted(out.items()))

    for r in results:
        print(f"{r['without_ref_hash']:10} {r['with_ref_hash']:10} {r['case']}")
    known = [r for r in results if r["type"] == "known fault"]
    print(f"\nKnown faults ({len(known)}): without reference hash -> {tally(known, 'without_ref_hash')}; "
          f"with reference hash -> {tally(known, 'with_ref_hash')}")
    print(f"Held-out mutations ({len(held)}): without reference hash -> {tally(held, 'without_ref_hash')}; "
          f"with reference hash -> {tally(held, 'with_ref_hash')}")
    print("Only FAIL counts as detection. INCOMPLETE means a required check could not run.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
