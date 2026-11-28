# REALDISP R4 analysis plan — DRAFT (not registered until the user approves)

Written 2026-11-28 after the R3 tuning grid (seeds 1001-1003, results/realdisp/r3_summary.md). Once approved, this file is
frozen (commit hash recorded in docs/decisions.md) **before** any evaluation seed is run. No change after that point.

## What R3 showed (tuning seeds only, descriptive)

| | No adaptation | Best federated (FedProx) | PH + align | PH + head | TLA |
|---|---|---|---|---|---|
| N1 natural displacement, post-change F1 | 0.384 | 0.447 | 0.555 | 0.569 | 0.546 |
| Injected S1-S3, mean of 8 variants | 0.797 | 0.832 | 0.820 | 0.870 | 0.825 |

- Pre-drift F1 0.97; moving the sensors drops it to 0.38. Every repair recovers part of that, none recovers most of it.
- Detector (PAMAP2 settings, unchanged): 0 false alarms; natural drift caught in 73% of client-runs within 20 rounds.
- Type classifier transferred from PAMAP2 says "virtual" almost always: recall 0.95 on injected virtual, **0.02 on injected
  real** (PAMAP2: 0.72). So on REALDISP, TLA behaves like input alignment and does not beat head-only retraining.
  With a perfect type (mode oracle) the injected mean would be 0.886, so typing could pay if the typer worked.
- Clean clients unaffected by every local repair (0.967).

## Confirmatory question (fixed in advance)

On **natural** sensor displacement (N1: ideal → self-placement recording at round 30, 5 of 14 clients), does the
label-light local repair pipeline beat doing nothing and beat federated retraining?

- Unit: one value per seed = mean post-change macro-F1 over that seed's 5 displaced clients.
- Seeds: the 10 evaluation seeds 42, 123, 999, 2024, 7, 11, 13, 17, 19, 23 (never run on REALDISP so far).
- Systems exactly as in R3 (code at the commit that registers this plan; PH δ 0.05, λ 8, cooldown 30; transferred typer).

| ID | Hypothesis | Test |
|---|---|---|
| H1 | TLA > no adaptation (frozen personalised) | Wilcoxon signed-rank, one-sided |
| H2 | TLA > best federated retraining (PH + FedProx, best federated system in R3) | Wilcoxon, one-sided |
| H3 | TLA vs PH + head-only retraining | Wilcoxon, two-sided (R3 suggests head ≥ TLA; reported either way) |
| H4 | Clean-client F1 under TLA is not more than 0.01 below no adaptation | non-inferiority, one-sided Wilcoxon on (TLA − frozen + 0.01) |

H1-H3: Holm correction over the three, α = 0.05. H4 is a separate safety check. Effect sizes: mean difference with 95%
bootstrap CI (10,000 resamples, seed-level), as on PAMAP2.

## Descriptive only (no tests)

- Injected S1-S3 on REALDISP for the main systems (frozen, FedProx, align, head, TLA, mode oracle), same 10 seeds.
- Detector false alarms / recall / delay; typer recall per true mode; typer choices on N1.
- Worst displaced client per system.

## Type classifier (decided by the user)

- **A — primary, confirmatory:** the PAMAP2 typer unchanged. H1-H4 are tested on A only.
- **B — additional, not confirmatory:** a typer refitted on REALDISP tuning episodes (seeds 1004-1010; injected virtual/real,
  same 14 label-free features and model family), checked on 1001-1003, then frozen and run on the same 10 evaluation seeds.
  Reported descriptively as "potential after adapting the typer" (TLA-B vs TLA-A, head-only and no adaptation, with
  bootstrap CIs, no p-values). B is built after this registration, so it cannot influence H1-H4.

## Run cost (estimate)

N1 confirmatory: 6 systems × 10 seeds = 60 streams (~20 min). Descriptive injected: 6 systems × 8 variants × 10 seeds =
480 streams (~2.5 h).
