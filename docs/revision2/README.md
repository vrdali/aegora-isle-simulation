# Revision 2 results (HCIS, second round)

Every v2 estimate reported in the article is produced by one command from the
deposited batch archives (Zenodo, https://doi.org/10.5281/zenodo.24143451,
version v2.0; SHA-256 of each archive in its `SHA256SUMS.txt`):

    python scripts/revision_analysis.py --data_root <folder with the unpacked archives> --out docs/revision2

The script reads the raw run CSVs, per-agent wealth logs and sidecars, not
derived summaries. The files in this folder are its output for the deposited
archives:

| File | Content |
|---|---|
| per_run.csv | one row per run: run length, wealth-record steps, subsistence event time, state at last record, commons/output events with and without the 50-step burn-in, final Gini scored with and without the inactive slots |
| subsistence_outcomes.csv | subsistence first / stopped by depletion first / reached step 10,000 without it, and state at the last wealth record |
| subsistence_at_risk.csv | at fixed steps: runs under observation without the event (last wealth record at or after the step, no entry by then), cumulative entries, and depletion stops before the step; the three add to the group size |
| subsistence_logrank.csv | log-rank tests against matched G1 (C:G1), follow-up ending at the last wealth record; the step-10,000 convention is listed for reference only |
| gini_contrasts.csv | final-Gini contrasts labelled batch:regime, Welch 95% CIs, Cohen's d, rank-biserial correlation (= Cliff's delta) |
| composition.csv | inactive-slot rescoring and the share of the all-agents gap it explains |
| ablations.csv | terminal subsistence state against C:G1: risk differences (Newcombe 95% CIs), Fisher p, Holm-adjusted p over the four levy variants |
| burn_in.csv | commons/output events with and without the 50-step burn-in, from the raw series |
| onset_persistence.csv | state at the first wealth record (step 100), entry by step 1,000 (end of the G3 warm-up), share of later records in the state |
| leave_replacement_out.csv | mean final Gini and outcome shares with and without the 23 runs that have a second attempt (A 7, B 8, C 3, E 1, G 1, H 3) |
| numbers.json | the same figures, by key, plus Levene's test, the G3 transfer statistics, the stationarity shifts, replaced runs and the largest policy-loss variance per batch |

Groups are labelled `batch:regime`, for example `A:G2` (batch A, rule-based) or
`C:G1` (batch C, ungoverned with matched composition).

Fault injection: `python scripts/fault_injection.py` writes
`docs/fault_matrix.csv` (clean controls and the eleven known faults, each
verified without and with the producer-recorded reference hash) and
`docs/fault_matrix_heldout.csv` (100 distinct seeded random mutations not used to design
the checks). Only FAIL counts as a detection; INCOMPLETE means a required check
could not run.

This folder supersedes `docs/revision_summaries/` on the branch
`docs/hcis-revision-statistics`, whose README cites the earlier deposit
(10.5281/zenodo.24039757) and a commit identifier from before the history
rewrite of 11 November 2026.
