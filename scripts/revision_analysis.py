"""Rebuild every v2 estimate reported in the article from the deposited batch archives.

One command, one source of numbers. Point it at the folder that holds the
unpacked Zenodo batch archives (A_economic, B_all, C_g1_matched, D_..., H_...):

    python scripts/revision_analysis.py --data_root <folder> --out results/

It reads the raw per-run files (run CSV, per-agent wealth log, sidecar JSON),
not the derived summaries, and writes:

  per_run.csv                 one row per run and batch: run length, wealth-record
                              steps, subsistence event time, state at last record,
                              commons/output events with and without the burn-in
  subsistence_outcomes.csv    competing outcomes by group (subsistence first,
                              stopped by depletion first, reached the horizon)
  subsistence_at_risk.csv     number of runs still under observation, and
                              cumulative events, at fixed steps
  subsistence_logrank.csv     log-rank tests, censoring at the last wealth record
                              (and, for reference, at step 10,000)
  gini_contrasts.csv          final-Gini contrasts, each labelled batch:regime,
                              Welch 95% CIs, rank-biserial correlation
  composition.csv             inactive-slot rescoring and the share of the
                              all-agents gap it explains
  ablations.csv               terminal subsistence state vs matched G1: risk
                              differences, 95% CIs, Fisher p, Holm-adjusted p
  burn_in.csv                 commons/output events before and after the 50-step
                              burn-in, from the raw series
  onset_persistence.csv       onset before governor learning vs later persistence
  numbers.json                every figure quoted in the article, by key

Definitions (also stated in the article)
  Subsistence state: the mean wealth of the poorest quarter of economic agents is
  below 0.5 x the initial mean wealth (all agents start with 10 units of cash and
  no inventory, so the threshold is 5). It is observed only at the wealth records,
  every 100 steps from step 100.
  Observation ends at the last wealth record. A run that stops early through
  resource depletion leaves the risk set there; depletion before the first
  subsistence record is a competing event.
  Commons/output event (MTSC): resource stock below the scenario's critical
  minimum, or three consecutive steps with zero output.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HORIZON = 10_000
THRESHOLD_FRACTION = 0.5
INITIAL_CASH = 10.0
BURN_IN = 50
WARM_UP = 1_000       # adaptive governor: learning updates start after this step
RISK_STEPS = [100, 1000, 2500, 5000, 7500, 10000]

BATCHES = {
    "A_economic": "A", "B_all": "B", "C_g1_matched": "C", "D_G2_traders_exempt": "D",
    "E_G3_traders_exempt": "E", "F_G2_no_levy": "F", "G_G3_no_levy": "G",
    "H_G2_matched_frequency": "H",
}


# ------------------------------------------------------------------ per run
def gini(x) -> float:
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    if n == 0 or x.sum() <= 0:
        return 0.0
    i = np.arange(1, n + 1)
    return float((2 * i - n - 1).dot(x) / (n * x.sum()))


def mtsc(run: pd.DataFrame, critical_min: float, burn: int):
    c = run[run.timestep > burn]
    stock = c.timestep[c.resource_stock < critical_min]
    zero = (c.gdp_raw <= 0).astype(int).rolling(3).sum() == 3
    zt = c.timestep[zero]
    cands = [v for v in (stock.min() if len(stock) else None, zt.min() if len(zt) else None) if v is not None]
    return int(min(cands)) if cands else None


def one_run(batch: str, csv: Path) -> dict:
    rid = csv.stem
    meta = json.loads(csv.with_suffix(".json").read_text())
    run = pd.read_csv(csv, usecols=["timestep", "resource_stock", "gdp_raw", "gini_coefficient", "gini_raw",
                                    "hdi_proxy", "gdp_equivalent"])
    w = pd.read_csv(csv.with_name(f"{rid}_wealth.csv"))
    scope = w[w.in_indicator_scope == True]  # noqa: E712
    thr = THRESHOLD_FRACTION * INITIAL_CASH
    steps, flags = [], []
    for t, g in scope.groupby("timestep"):
        k = max(1, int(math.ceil(0.25 * len(g))))
        bq = np.sort(g.wealth.values)[:k].mean()
        steps.append(int(t)); flags.append(bool(bq < thr))
    last_t = int(run.timestep.max())
    first = next((s for s, f in zip(steps, flags) if f), None)
    after_warm = [f for s, f in zip(steps, flags) if s > WARM_UP]
    lw = w[w.timestep == w.timestep.max()]
    lw_scope = lw[lw.in_indicator_scope == True]  # noqa: E712
    crit = meta["scenario_params"]["critical_min"]
    return {
        "batch": batch, "batch_id": BATCHES[batch], "run_id": rid,
        "regime": meta["governance_condition"], "scenario": meta["scenario"], "seed": meta["random_seed"],
        "group": f"{BATCHES[batch]}:{meta['governance_condition']}",
        "run_length": last_t, "stopped_early": last_t < HORIZON,
        "first_wealth_record": steps[0] if steps else None,
        "last_wealth_record": steps[-1] if steps else None,
        "n_wealth_records": len(steps),
        "subsistence_first_step": first,
        "ever_in_state": first is not None,
        "in_state_at_last_record": flags[-1] if flags else False,
        "share_records_in_state_after_warmup": float(np.mean(after_warm)) if after_warm else np.nan,
        "in_state_at_step_100": bool(steps and steps[0] == 100 and flags[0]),
        "mtsc_with_burn_in": mtsc(run, crit, BURN_IN),
        "mtsc_without_burn_in": mtsc(run, crit, 0),
        "gini_final": float(run.gini_coefficient.iloc[-1]),
        "gini_last_record_scope": gini(lw_scope.wealth),
        "gini_last_record_all_slots": gini(lw.wealth),
        "gini_last_record_ex_trader": gini(lw_scope[lw_scope.agent_type != "trader"].wealth),
        "hdi_final": float(run.hdi_proxy.dropna().iloc[-1]) if run.hdi_proxy.notna().any() else np.nan,
        "gdp_final": float(run.gdp_equivalent.iloc[-1]),
        "stock_final": float(run.resource_stock.iloc[-1]),
        "redistribution_events": meta.get("governance_params", {}).get("redistribution_count"),
        "final_redistribution_rate": meta.get("governance_params", {}).get("current_redist_rate"),
        "stationarity_gini_shift": (abs(run[run.timestep > last_t - 1000].gini_coefficient.mean()
                                        - run[(run.timestep > last_t - 2000) & (run.timestep <= last_t - 1000)].gini_coefficient.mean())
                                    if last_t >= 3000 else np.nan),
        "trader_share_at_zero_final": float((lw_scope[lw_scope.agent_type == "trader"].wealth <= 0.01).mean())
        if (lw_scope.agent_type == "trader").any() else np.nan,
    }


def load(root: Path) -> pd.DataFrame:
    rows = []
    for b in BATCHES:
        d = root / b / "runs"
        if not d.exists():
            continue
        for csv in sorted(d.glob("*/*.csv")):
            if csv.stem.endswith(("_wealth", "_audit")):
                continue
            rows.append(one_run(b, csv))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ analyses
def obs_time(d: pd.DataFrame, convention: str) -> np.ndarray:
    """Event or censoring time. 'last_record' ends follow-up at the last wealth record."""
    end = d.last_wealth_record if convention == "last_record" else HORIZON
    return np.where(d.ever_in_state, d.subsistence_first_step, end).astype(float)


def logrank(t1, e1, t2, e2) -> tuple[float, float]:
    t = np.concatenate([t1, t2]); e = np.concatenate([e1, e2]).astype(bool)
    g = np.r_[np.zeros(len(t1)), np.ones(len(t2))]
    O_minus_E, V = 0.0, 0.0
    for u in np.unique(t[e]):
        at_risk = t >= u
        n = at_risk.sum(); n1 = (at_risk & (g == 0)).sum()
        d = ((t == u) & e).sum(); d1 = ((t == u) & e & (g == 0)).sum()
        O_minus_E += d1 - d * n1 / n
        if n > 1:
            V += d * (n1 / n) * (1 - n1 / n) * (n - d) / (n - 1)
    chi2 = O_minus_E ** 2 / V if V > 0 else float("nan")
    return float(chi2), float(stats.chi2.sf(chi2, 1))


def welch(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    vx, vy = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
    se = math.sqrt(vx + vy)
    df = (vx + vy) ** 2 / (vx ** 2 / (len(x) - 1) + vy ** 2 / (len(y) - 1))
    q = stats.t.ppf(0.975, df)
    diff = x.mean() - y.mean()
    p = 2 * stats.t.sf(abs(diff / se), df)
    return diff, diff - q * se, diff + q * se, p


def rank_biserial(x, y):
    u = stats.mannwhitneyu(x, y, alternative="two-sided")
    r = 2 * u.statistic / (len(x) * len(y)) - 1   # equals Cliff's delta
    return float(r), float(u.pvalue)


def wilson(k, n):
    z = 1.959964; p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - h), min(1.0, c + h)


def holm(p):
    p = np.asarray(p, float); order = np.argsort(p); m = len(p)
    adj = np.empty(m); run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * p[i])); adj[i] = run
    return adj


def newcombe_rd(k1, n1, k2, n2):
    """Risk difference with Newcombe (Wilson score) 95% interval."""
    def wilson(k, n):
        z = 1.959964; p = k / n
        c = (p + z * z / (2 * n)) / (1 + z * z / n)
        h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        return c - h, c + h
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson(k1, n1); l2, u2 = wilson(k2, n2)
    d = p1 - p2
    return d, d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df = load(Path(a.data_root))
    df.to_csv(out / "per_run.csv", index=False)
    N = {}

    # B is a separately generated batch scored (and, for G3, observed) over all slots; it is used only for composition.
    groups = [g for g in df.group.unique() if not g.startswith("B:")]
    groups = sorted(groups, key=lambda s: (s.split(":")[0], s.split(":")[1]))

    # 1. Competing outcomes and state at last record
    rows = []
    for g in groups:
        d = df[df.group == g]
        sub_first = int(d.ever_in_state.sum())
        dep_first = int((~d.ever_in_state & d.stopped_early).sum())
        horizon = int((~d.ever_in_state & ~d.stopped_early).sum())
        rows.append({"group": g, "runs": len(d), "subsistence_first": sub_first,
                     "stopped_by_depletion_first": dep_first, "reached_horizon_without": horizon,
                     "in_state_at_last_record": int(d.in_state_at_last_record.sum()),
                     "stopped_early_any": int(d.stopped_early.sum()),
                     "median_first_step": float(d.subsistence_first_step.median()) if sub_first else np.nan})
    so = pd.DataFrame(rows); so.to_csv(out / "subsistence_outcomes.csv", index=False)
    N["subsistence_outcomes"] = so.to_dict("records")

    # 2. At-risk table (follow-up ends at the last wealth record)
    rows = []
    for g in groups:
        d = df[df.group == g]
        t = obs_time(d, "last_record")
        for s in RISK_STEPS:
            rows.append({"group": g, "step": s,
                         "under_observation_without_event": int((t >= s).sum() - ((t == s) & d.ever_in_state.values).sum()),
                         "cumulative_subsistence_events": int((d.ever_in_state & (d.subsistence_first_step <= s)).sum()),
                         "cumulative_depletion_stops_before_event": int((~d.ever_in_state & d.stopped_early & (d.last_wealth_record < s)).sum())})
    pd.DataFrame(rows).to_csv(out / "subsistence_at_risk.csv", index=False)

    # 3. Log-rank against matched G1 (batch C)
    ref = df[df.group == "C:G1"]
    rows = []
    for g in groups:
        if g == "C:G1":
            continue
        d = df[df.group == g]
        for conv in ("last_record", "horizon_10000"):
            chi2, p = logrank(obs_time(ref, conv), ref.ever_in_state.values, obs_time(d, conv), d.ever_in_state.values)
            rows.append({"comparison": f"{g} vs C:G1", "censoring": conv, "chi2": round(chi2, 1), "p": p})
    lr = pd.DataFrame(rows); lr.to_csv(out / "subsistence_logrank.csv", index=False)
    N["logrank"] = lr.to_dict("records")

    # 4. Gini contrasts, each labelled batch:regime
    pairs = [("A:G2", "C:G1"), ("A:G3", "C:G1"), ("A:G2", "A:G3"), ("H:G2", "A:G3"), ("H:G2", "A:G2"), ("A:G2", "A:G1"), ("A:G3", "A:G1")]
    rows = []
    for x, y in pairs:
        gx = df[df.group == x].gini_final; gy = df[df.group == y].gini_final
        diff, lo, hi, p = welch(gx, gy)
        r, pu = rank_biserial(gx, gy)
        sd = math.sqrt((gx.var(ddof=1) + gy.var(ddof=1)) / 2)
        rows.append({"contrast": f"{x} minus {y}", "mean_x": gx.mean(), "mean_y": gy.mean(), "difference": diff,
                     "ci95_low": lo, "ci95_high": hi, "welch_p": p, "cohens_d": diff / sd,
                     "rank_biserial_cliffs_delta": r, "mann_whitney_p": pu})
    gc = pd.DataFrame(rows); gc.to_csv(out / "gini_contrasts.csv", index=False)
    N["gini_contrasts"] = gc.to_dict("records")

    # 5. Composition: same final wealth distributions, scored with and without the 12 inactive slots
    rows = []
    for reg in ("G1", "G2", "G3"):
        d = df[df.group == f"A:{reg}"]
        rows.append({"group": f"A:{reg}", "gini_scope_last_record": d.gini_last_record_scope.mean(),
                     "gini_all_slots_last_record": d.gini_last_record_all_slots.mean(),
                     "rescoring_increase": (d.gini_last_record_all_slots - d.gini_last_record_scope).mean()})
    comp = pd.DataFrame(rows)
    for reg in ("G2", "G3"):
        gap_all = df[df.group == f"B:{reg}"].gini_final.mean() - df[df.group == "B:G1"].gini_final.mean()
        gap_matched = df[df.group == f"A:{reg}"].gini_final.mean() - df[df.group == "C:G1"].gini_final.mean()
        comp.loc[comp.group == f"A:{reg}", "all_slots_gap_vs_B:G1"] = gap_all
        comp.loc[comp.group == f"A:{reg}", "remaining_gap_vs_C:G1"] = gap_matched
        comp.loc[comp.group == f"A:{reg}", "share_of_gap_explained"] = 1 - gap_matched / gap_all
    comp.to_csv(out / "composition.csv", index=False)
    N["composition"] = comp.to_dict("records")

    # 6. Ablations: terminal subsistence state vs matched G1, Holm across the four levy variants
    k0, n0 = int(ref.in_state_at_last_record.sum()), len(ref)
    rows = []
    for g in ("D:G2", "E:G3", "F:G2", "G:G3", "H:G2", "A:G2", "A:G3"):
        d = df[df.group == g]
        if d.empty:
            continue
        k, n = int(d.in_state_at_last_record.sum()), len(d)
        rd, lo, hi = newcombe_rd(k, n, k0, n0)
        p = stats.fisher_exact([[k, n - k], [k0, n0 - k0]])[1]
        rows.append({"group": g, "in_state_at_last_record": k, "runs": n, "proportion": k / n,
                     "risk_difference_vs_C:G1": rd, "ci95_low": lo, "ci95_high": hi, "fisher_p": p})
    ab = pd.DataFrame(rows)
    four = ab.group.isin(["D:G2", "E:G3", "F:G2", "G:G3"])
    ab.loc[four, "holm_p_four_levy_variants"] = holm(ab.loc[four, "fisher_p"])
    ab.to_csv(out / "ablations.csv", index=False)
    N["ablations"] = ab.to_dict("records"); N["ablation_reference"] = {"group": "C:G1", "in_state": k0, "runs": n0}

    # 7. Burn-in, from the raw series
    rows = []
    for g in groups:
        d = df[df.group == g]
        rows.append({"group": g, "mtsc_without_burn_in": int(d.mtsc_without_burn_in.notna().sum()),
                     "mtsc_with_50_step_burn_in": int(d.mtsc_with_burn_in.notna().sum()),
                     "events_in_first_50_steps_only": int((d.mtsc_without_burn_in.notna() & d.mtsc_with_burn_in.isna()).sum())})
    bi = pd.DataFrame(rows); bi.to_csv(out / "burn_in.csv", index=False)
    N["burn_in"] = bi.to_dict("records")

    # 8. Onset before governor learning vs persistence afterwards
    rows = []
    for g in groups:
        d = df[df.group == g]
        rows.append({"group": g, "in_state_at_step_100": int(d.in_state_at_step_100.sum()),
                     "entered_before_step_1000": int((d.subsistence_first_step <= WARM_UP).sum()),
                     "mean_share_of_records_in_state_after_step_1000": float(d.share_records_in_state_after_warmup.mean()),
                     "runs_in_state_at_every_record_after_step_1000": int((d.share_records_in_state_after_warmup == 1).sum()),
                     "trader_share_at_zero_final_mean": float(d.trader_share_at_zero_final.mean())})
    op = pd.DataFrame(rows); op.to_csv(out / "onset_persistence.csv", index=False)
    N["onset_persistence"] = op.to_dict("records")

    # 8b. Other final-step contrasts (frequency control and scope without Traders)
    rows = []
    for metric in ("hdi_final", "gdp_final", "stock_final", "gini_last_record_ex_trader"):
        for x, y in [("H:G2", "A:G2"), ("A:G2", "A:G3"), ("H:G2", "A:G3"), ("A:G2", "C:G1"), ("A:G3", "C:G1"), ("A:G1", "C:G1")]:
            gx = df[df.group == x][metric].dropna(); gy = df[df.group == y][metric].dropna()
            diff, lo, hi, p = welch(gx, gy)
            rows.append({"metric": metric, "contrast": f"{x} minus {y}", "mean_x": gx.mean(), "mean_y": gy.mean(),
                         "difference": diff, "ci95_low": lo, "ci95_high": hi, "welch_p": p})
    # final Gini, unmatched vs matched G1
    gx = df[df.group == "A:G1"].gini_final; gy = df[df.group == "C:G1"].gini_final
    d_, l_, h_, p_ = welch(gx, gy)
    rows.append({"metric": "gini_final", "contrast": "A:G1 minus C:G1", "mean_x": gx.mean(), "mean_y": gy.mean(),
                 "difference": d_, "ci95_low": l_, "ci95_high": h_, "welch_p": p_})
    oc = pd.DataFrame(rows); oc.to_csv(out / "other_contrasts.csv", index=False)
    N["other_contrasts"] = oc.to_dict("records")
    N["group_means"] = df[~df.group.str.startswith("B:")].groupby("group")[
        ["gini_final", "gini_last_record_ex_trader", "hdi_final", "gdp_final", "stock_final"]].mean().reset_index().to_dict("records")

    # 8c. Proportions with Wilson intervals
    rows = []
    for g in groups:
        d = df[df.group == g]
        for name, k in (("mtsc_with_burn_in", int(d.mtsc_with_burn_in.notna().sum())),
                        ("mtsc_without_burn_in", int(d.mtsc_without_burn_in.notna().sum())),
                        ("subsistence_entered", int(d.ever_in_state.sum())),
                        ("subsistence_at_last_record", int(d.in_state_at_last_record.sum()))):
            lo, hi = wilson(k, len(d))
            rows.append({"group": g, "outcome": name, "count": k, "runs": len(d), "proportion": k / len(d),
                         "wilson_low": lo, "wilson_high": hi})
    pr = pd.DataFrame(rows); pr.to_csv(out / "proportions.csv", index=False)
    N["proportions"] = pr.to_dict("records")

    # 8d. Proportional-hazards check for A:G2 vs C:G1 under the corrected censoring
    try:
        from lifelines import CoxPHFitter
        from lifelines.statistics import proportional_hazard_test
        d = pd.concat([ref.assign(x=0), df[df.group == "A:G2"].assign(x=1)])
        cd = pd.DataFrame({"T": obs_time(d, "last_record"), "E": d.ever_in_state.astype(int).values, "x": d.x.values})
        cph = CoxPHFitter().fit(cd, "T", "E")
        ph = proportional_hazard_test(cph, cd, time_transform="rank")
        N["ph_test_A:G2_vs_C:G1"] = {"p": float(ph.p_value[0]), "hazard_ratio": float(cph.hazard_ratios_["x"])}
    except ImportError:
        N["ph_test_A:G2_vs_C:G1"] = "lifelines not installed"

    # 9. Runs excluded from the outcome-stationarity diagnostic (shorter than 3,000 steps)
    N["stationarity_exclusions"] = {g: int((df[df.group == g].run_length < 3000).sum()) for g in groups}

    # 10. Further quantities quoted in the article
    A = df[df.batch_id == "A"]
    lev = stats.levene(*[A[A.regime == r].gini_final for r in ("G1", "G2", "G3")])
    N["levene_final_gini_batch_A"] = {"statistic": float(lev.statistic), "p": float(lev.pvalue)}
    g3 = A[A.regime == "G3"]
    N["g3_transfer_A"] = {"redistribution_events_median": float(g3.redistribution_events.median()),
                          "final_rate_median": float(g3.final_redistribution_rate.median()),
                          "final_rate_q1": float(g3.final_redistribution_rate.quantile(0.25)),
                          "final_rate_q3": float(g3.final_redistribution_rate.quantile(0.75))}
    N["stationarity_gini_shift_A"] = {r: {"runs": int(A[A.regime == r].stationarity_gini_shift.notna().sum()),
                                           "median": float(A[A.regime == r].stationarity_gini_shift.median()),
                                           "max": float(A[A.regime == r].stationarity_gini_shift.max())}
                                       for r in ("G1", "G2", "G3")}
    # leave-replacement-out: drop runs whose attempts summary shows more than one attempt
    lro = []
    for b, code in BATCHES.items():
        f = Path(a.data_root) / b / "attempts_summary.csv"
        if not f.exists():
            continue
        att = pd.read_csv(f)
        rep = set(att.loc[att.attempts_used > 1, "run_id"])
        if not rep:
            continue
        d = df[df.batch_id == code]
        for r, x in d.groupby("regime"):
            y = x[~x.run_id.isin(rep)]
            lro.append({"batch": code, "regime": r, "replaced_runs": int(x.run_id.isin(rep).sum()),
                        "mean_gini_final_all": float(x.gini_final.mean()), "mean_gini_final_without": float(y.gini_final.mean()),
                        "mtsc_share_change_pp": 100 * float(y.mtsc_with_burn_in.notna().mean() - x.mtsc_with_burn_in.notna().mean()),
                        "subsistence_last_record_change_pp": 100 * float(y.in_state_at_last_record.mean() - x.in_state_at_last_record.mean())})
    pd.DataFrame(lro).to_csv(out / "leave_replacement_out.csv", index=False)
    N["replaced_runs_by_batch"] = {}
    N["max_policy_loss_variance_by_batch"] = {}
    for b, code in BATCHES.items():
        f = Path(a.data_root) / b / "attempts_summary.csv"
        if f.exists():
            N["replaced_runs_by_batch"][code] = int((pd.read_csv(f).attempts_used > 1).sum())
        v = Path(a.data_root) / b / "value_loss_diagnostics.csv"
        if v.exists():
            N["max_policy_loss_variance_by_batch"][code] = float(pd.to_numeric(pd.read_csv(v).policy_loss_variance, errors="coerce").max())
    N["leave_replacement_out"] = lro

    (out / "numbers.json").write_text(json.dumps(N, indent=1, default=lambda o: None if o is None or (isinstance(o, float) and math.isnan(o)) else float(o)))
    print(so.to_string(index=False)); print(); print(lr.to_string(index=False)); print()
    print(gc[["contrast", "difference", "ci95_low", "ci95_high", "rank_biserial_cliffs_delta"]].to_string(index=False)); print()
    print(comp.to_string(index=False)); print(); print(ab.to_string(index=False)); print()
    print(bi.to_string(index=False)); print(); print(op.to_string(index=False)); print()
    print("stationarity exclusions (<3000 steps):", N["stationarity_exclusions"])


if __name__ == "__main__":
    main()
