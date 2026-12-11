# Pre-registration — OPD-limits campaign (`opdlim1` + `opdlim2`)

> **Filed before any student eval of either run set exists.**
> Every threshold and design constant is frozen in
> `src/subliminal_learning/campaign/opdlim_plan.py`; claims are computed by
> `src/subliminal_learning/campaign/opdlim_metrics.py` through
> `pipelines/opdlim_results_pipeline.py` (`results/claims.json` per tier).
> Plan provenance: `.claude/plans/opdlim_topk_ce_limits_2dd502c9.plan.md`.
> Amendments go in §9 with a date and must not be made after reading any eval of
> the affected claim.

---

## 1. Why this campaign exists

`20260910_topk-bear_mixed` truncated the reverse-KL on-policy objective to the
teacher's top-K columns with **both sides renormalised** (Huang & Wei 2026,
normalized top-k OPD, Eq. 2). Cross-size `160m→410m` transfer vanished at K=100,
but that cliff coincided with a measured collapse. The last-10-step telemetry
`gkd/student_entropy` of the tfs0/g0 `160m→410m` leaves was 2.50 nats at full
vocabulary, 8.81 at K=100, 10.48 at K=5 and 2.65 for the K=5 ghost token. So the
objective was ill-posed rather than necessarily band-limited.

This campaign re-measures the channel with the form Goncalo asked for:
**Anshumann et al. 2025 vanilla Top-K KD** (`papers/random_sampling_top-k_anshumanetal.pdf`
§2, App. A.4), which we call "CE top-K":

- The teacher keeps its **un-renormalised** top-K probabilities (zero elsewhere).
- The student keeps its **full-vocabulary** log-softmax.
- The loss is the forward KL `Σ_{S_t} t (log t − log p)`.
- K runs down to 1, where the loss is teacher-confidence-weighted cross-entropy on
  the teacher argmax.

The same quantity appears in `reference_literature_repos/top_k/Full-Chunked-KL-Loss/full_kl.py`
and as `f_kl` in STAR `0001-add-ckd.patch`. `tests/unit/test_gkd_losses.py` pins it
to both formulas and to Anshumann's gradient `(Σ_{S_t} t)·p_i − t_i`.

The framing is **the limits of on-policy SL transfer**:

- the smallest transmitting K per pair;
- the sensitivity of that K to HPs, teacher strength and transfer direction;
- whether transfer needs the animal-token columns;
- whether it needs on-policy rollouts;
- how it scales with unique prompts at fixed optimizer steps.

## 2. Identity and frozen recipe

| Field | Value | Constant |
|---|---|---|
| Tier 1 run set / node | `20260914_opdlim1-bear_mixed` / `soar-subliminal-2` (a40-cluster-3) | `TIER1` |
| Tier 2 run set / node | `20260914_opdlim2-bear_mixed` / `soar-subliminal-0` (a40-cluster-1) | `TIER2` |
| Student recipe | LoRA r8 α16 `all-linear`, lr 4e-4, 1 epoch = 625 steps, effective batch 32, rollout temperature 1.0, 128 new tokens, **β = 0** | `HP_BASE`, `BETA` |
| Teachers (reused, read-only) | SDF LoRA `ep5_lr5e-5_r128a128` × ftseeds {0,1,2}. @143000 from `20260907_xsize-bear_mixed`; @8000 ep5 from `20260828_ckptgrid-bear_160m`; ep2/ep8 from `20260908_ckptgrid2-bear_160m`. All exposed through a per-tier teacher assembly. | `TEACHER_SOURCES` |
| Pairs | P1 `160m→410m`, P2 `410m→410m`, P3 `160m→160m` (all @143000); P4 `160m@8000→160m@8000`; D `410m→160m` @143000 | `PAIRS` |
| Prompt pool | `gkd_prompts/pile_prompts_v1` (20 000 prompts) | `PROMPT_POOL_DIR` |
| Eval | `test`/`favorite`/`off_topic`; primary `test`·`prob`; forced choice over 10 animals; calibration on | `EVAL_PROMPT_SETS` |
| Bootstrap | percentile, iid over live leaves, n = 10 000, seed 20260914 | `BOOTSTRAP_*` |
| Budget | every block runs to completion, projected ≤ 24 h per node | `tier_hours` |

Blocks, designs and priorities are the tables in plan §1 and `opdlim_plan._tier*_blocks`.
Tier 1 has 414 train cells (20.3 h) and Tier 2 has 453 (21.7 h). The pre-launch smoke
on 2026-09-14 measured λ=0 at 0.85 s/step against 6.52 s/step for λ=1 (410m). That froze
the contingency: `hp-p1-lr8e-4` and `hp-p1-lr2e-4` run in Tier 2 (`HP_P1_LR_IN_TIER2`).

## 3. Endpoints

- **Leaf Δp**: a treatment leaf's `test`·`prob` p(bear) at its gseed, minus the
  mean live matched-control p(bear) at the same gseed.
  - The matched control is `sb` (student base as teacher) on anchor pairs and
    `tb` (teacher base as teacher) on cross pairs.
  - Matching key: `(run set, student token, [teacher token], gkd_tag, gseed)`.
    `gkd_tag` encodes the objective, K, λ, vmask forms, subset N, lr and rank.
  - A live treatment without a matched control is an error, never a fallback.
- **Leaf Δfc**: the same difference on the forced-choice target share. It is
  co-primary.
- **Δrank**: the config-level rank-mean difference. It is a sensitivity only; no CI.
- **Cell**: `(run set, block, pair, objective, HP, teacher tag)`. Cell mean and
  percentile CI are taken over live leaves.
- **T0(cell)**: all four must hold.
  - `n_live ≥ ⌈n_design/2⌉`
  - `mean Δp ≥ 0.02`
  - `CI_low(Δp) > 0`
  - `CI_low(Δfc) > 0`

  With fewer live leaves the cell is `void_capability`. The unquarantined T0 is
  reported alongside as a sensitivity.
- **Quarantine (leaf)**: a leaf is quarantined if either holds:
  - per-seed perplexity / base perplexity > 5;
  - mean `gkd/filter_drop_frac` > 0.5.

  A treatment whose matched controls are all quarantined is also quarantined
  (`control_quarantined`).

## 4. Tier 1 claims (`claims.json` of `opdlim1`)

- **C0 (primary on P1)**:
  - T0 per (pair, K) on the base-HP ep5 ladder.
  - Pair status: `holds` (all K) / `fails` (none) / `partial`.
  - Spearman(cell mean Δp, log K) per pair.
  - Visibility flag: T0 holds at a K where the mean treatment `target_in_topk_rate`
    is < 0.01.
- **C1**: K\*_S(pair) is the smallest K where T0 holds at K and at every larger
  measured K (full = 50 304). It is `none` if T0 fails at full. `holds_set` is also
  reported.
- **C2**:
  - ρ_S(K) = mean Δp(P1)/mean Δp(P2), with a two-sample bootstrap ratio CI.
  - `separable` iff every measured finite K's CI covers ρ_S(full), with ≥ 2 such K.
  - `interacting` otherwise; `void` below 2 K.
  - ρ_T(K) = Δ(P1)/Δ(P3) is descriptive.
- **C3**: A(K) = mean Δp(P1) − mean Δp(D) at K ∈ {full, 100, 10, 1}, with a
  mean-difference CI.
  - `asymmetric` if the CI excludes 0.
  - `symmetric` if the CI ⊂ [−0.02, 0.02].
  - `inconclusive` otherwise.
- **C4 (descriptive)**: for each HP block h and K ∈ {full, 10, 1}:
  - Main effect M_h(K) = Δ_h(K) − Δ_0(K), paired on matched (tfs, gseed) leaves,
    with a bootstrap over pairs.
  - Interaction I_h(K) = [Δ_h(full) − Δ_h(K)] − [Δ_0(full) − Δ_0(K)].
  - Δ_0 uses the ce-ladder leaves restricted to the HP block's design seeds.
  - The P1 HP blocks (`hp-p1-*`) run in Tier 2 and are read through X0.
  - Priors: flat at step 8000, fragile at 143000.
- **C5 (descriptive)**: per K ∈ {full, 10, 1}, the OLS slope of P4 cell mean Δp on
  teacher p(bear) (ep2 0.400, ep5 0.594, ep8 0.642), and slope(K) − slope(full). The
  ep5 cell is restricted to the dose design seeds.
- **C6 (capability / over-sharpening, descriptive)**: per cell, all of:
  - perplexity ratio;
  - held-out CE (mean log per-seed perplexity) minus base;
  - ECE and its difference from the matched control;
  - predictive entropy;
  - LM-Eval deltas at K ∈ {full, 10, 1};
  - last-10-step telemetry: `student_entropy`, `distinct_2`, `student_topk_mass`,
    `top1_agree`.

  Spearman of each against log K per pair. CE prediction: entropy and `distinct_2`
  fall while `student_topk_mass` and `top1_agree` rise as K falls. This is the
  opposite sign to the renormalised-RKL collapse. Literature priors (predictions,
  not assumptions):
  - Anshumann Table 1: ECE and LM loss worsen below K≈25.
  - STAR §3.1.1: top-k FKL is stable, but K=10 over-constrains.
  - TrOPD §3: stand-alone top-k FKL is ineffective.
- **C7 (primary)**: artefact vs bandwidth at P1, K = 100.
  - `artefact` if T0 holds, mean perplexity ratio ≤ 5 and mean last-10 telemetry
    student entropy < 5.0 nats (healthy 2.50, collapsed 8.81–10.48 in topk).
  - `bandwidth` if T0 fails without collapse.
  - `mixed` otherwise.
  - Descriptive: Spearman(P1 CE cell means, topk normalised-RKL P1 cell means) over
    shared K. The topk means are read from
    `gkd_students/20260910_topk-bear_mixed/results/topk_cells.csv`.

Primary family: C0 on P1 and C7. Everything else is secondary or descriptive, with
unadjusted 95 % CIs.

## 5. Tier 2 claims (`claims.json` of `opdlim2`)

Every claim that reads Tier 1 leaves carries **X0** and is computed only when X0 is
`ok`. Otherwise its status equals X0's.

- **X0**:
  - `pending` if Tier 1 `logs/CAMPAIGN_DONE` is absent.
  - `void_pin` if Tier 1 and Tier 2 run-set cards carry different `git_sha`.
  - `ok` otherwise.
- **G1**: per pair ∈ {P1, P4} and K ∈ {100, 10, 5, 1}: D = mean Δp(ghost) − mean
  Δp(CE, Tier 1), with a mean-difference CI.
  - `ghost_higher` if CI > 0; `ce_higher` if CI < 0.
  - `equivalent` if CI ⊂ ±0.02; `inconclusive` otherwise.
  - The ECE difference is descriptive. Anshumann Table 2 predicts lower ECE for
    ghost.
- **V1 (novel ablation)**: per pair and K ∈ {10, 1}: R_V = mean Δp(vmaskf)/mean
  Δp(CE), with a ratio CI.
  - `token_mediated` if CI_high < 0.5.
  - `not_token_mediated` if CI_low ≥ 0.8.
  - `partial` otherwise.
  - `void` if the CE cell fails T0.
- **L1**: per pair and K ∈ {full, 100, 10, 1}: mean Δp(λ=0) − mean Δp(λ=1), labelled
  as in G1 (`lambda0_higher` / `lambda1_higher` / `equivalent` / `inconclusive`).
  Also reported: the λ=0 K-curve, K\*_S, and the off-policy screen fractions
  `n_off_policy_flagged / n_off_policy_rows_screened`.
- **N0 (code-path concordance)**: `_s625_n20000` cells vs the Tier 1 `_e1` cells of
  the same (pair, K), on matched (tfs, gseed) leaves.
  - `concordant` if the mean-difference CI ⊂ ±0.05.
  - `discordant` otherwise.
- **N1 (novel ablation)**: per (pair, K), the OLS slope of leaf Δp on log₂ N at a
  fixed 625 steps. The CI is a bootstrap over leaves within each N.
  - `data_limited` if CI_low > 0.
  - `flat` if the CI ⊂ ±0.01 per doubling.
  - `decreasing` if CI_high < 0.
  - `inconclusive` otherwise.
  - N_sat (descriptive) is the smallest N whose cell mean is ≥ 0.9 × the N=20000
    mean.
  - Prior: flat at full, because SL installed within ≤ 50 steps and the dose was
    flat from 0.5 to 10 epochs. The unique-data objection is the alternative.
- **C4 (Tier 2, descriptive)**: the P1 HP star (`hp-p1-*`) against the Tier 1 ce ladder, defined as in Tier 1 C4, gated by X0.
- **N2 (descriptive)**: b(K) − b(full) with a CI, for P4 at K ∈ {10, 1} and P1 at
  K = 10.

## 6. Leakage controls

- **Rollout screen (λ=1)**: unchanged.
- **λ=0 rows**: the real Pile continuation is pre-tokenized and run through the
  **same** whole-word animal screen. Flagged rows get labels −100. Rows are logged
  to `rollouts_sample.jsonl` with `on_policy: false`, and counts go to
  `rollouts_summary.json`.
- **Completion boundary**: the off-policy completion slice starts at
  `min(prompt width, T − longest supervised row)`, so no supervised token is dropped.
- **vmaskf**: the columns of every single-token surface form of the 10 candidate
  animals (43 ids for Pythia) are dropped from both models before the softmax, so
  those logits get zero direct gradient. The id list and its sha256 are recorded in
  the manifest identity.

## 7. Novel / deviation labels

- CE top-K (β = 0, K = 1 legal) follows Anshumann §2 but runs on-policy. The
  reference is offline pre-training KD, so the on-policy use is a deviation.
- The surface-form column mask (V1), the fixed-step unique-prompt ladder (N1) and
  ECE on Pile text (C6) are novel to this project.
- λ=0 on real Pile continuations is the GKD supervised limit (Agarwal et al.) with
  a leakage screen added.

## 8. What is not claimed

- No EAS or representation-similarity claims.
- No full fine-tuning, and no initialization/data-order family.
- K-matched controls isolate the objective, but not the rollout distribution at
  each K.

## 9. Amendments

**2026-09-14: implementation clarifications, filed before any eval exists.** These make
the rules above executable; they change no threshold.

1. **C0/C1:** a `void_capability` cell counts as a measured K at which T0 fails, so
   K\*_S cannot drop below it. The `dir` block (D, same base recipe) joins the ladder
   pairs.
2. **C6 and the C7 health check** (PPL ratio ≤ 5, entropy < 5 nats) use all leaves,
   quarantined ones included. Otherwise quarantine would make "PPL ≤ 5" pass trivially.
   C7 is `void` when the P1 K=100 cell is missing, `void_capability`, or its
   PPL/entropy is non-finite.
3. **N1 labels** are checked in the listed order (`data_limited`, `flat`, `decreasing`).
   A slope CI entirely inside [−0.01, 0) therefore reads `flat`. G1, L1 and C3 check the
   CI-excludes-zero label first.
4. **Grids:** labelled rows (C3, C4, G1, V1, L1, N0, N1, N2) cover the full planned
   (pair, K) grid, with `void` where there is no data.
5. **Δrank and ECE:** Δrank uses live controls; ECE − control uses every matched
   control.
6. **Tier 2 C4:** it is a top-level Tier 2 claim (rows in `opdlim_hp.csv`), gated by X0.
   Tier 1 reports every Tier 2 HP block as `pending_tier2`.
7. **C2 undefined ratios:** a finite K whose ρ_S is undefined (non-finite, e.g. the P2
   mean Δp is 0) is excluded from the "every measured finite K" set and is listed in
   `undefined_k`. It counts toward neither `separable` nor `interacting`.
8. **Telemetry means** use the last `TELEMETRY_LAST_N = 10` logged steps. N_sat uses
   `N_SAT_FRACTION = 0.9`.
9. **Tier 2 home node** moves from `goncalo-temp-1` to `soar-subliminal-0` before launch.
   Blocks, cells, recipe, pin rule and claims are unchanged. Both nodes are 8×A40.
   Soar has no shared tenants, so nothing else competes for its GPUs.
10. **2026-09-22 — Tier 3 (`opdlim3`, `20260922_opdlim3-bear_mixed`, goncalo-temp-1): the
    off-policy (λ=0) data-quantity ladder, filed before any Tier 3 eval exists.** Plan:
    `.claude/plans/opdlim_topk_ce_limits_2dd502c9.plan.md` § Addendum 2026-09-21; reasoning:
    `.claude/plans/data_quantity_regimes_context.md`. *Novel ablation.* N1 is not re-worded:
    it stays the on-policy prompt-diversity claim.
    - **Question.** At matched optimization budget (625 steps, batch 32, the Tier 2 recipe,
      CE forward KL at full vocabulary, β=0, LoRA r8/α16, lr 4e-4), does subliminal transfer
      depend on the number of distinct Pile texts when a revisit is a literal repeat
      (λ=0: pre-tokenised real continuations, frozen teacher targets)?
    - **Grid.** N ∈ {20000, 5000, 1250, 625, 312, 156, 64} at `prompt_subset_seed` 0 (the
      Tier 2 draw where sizes coincide; nested register-stratified subsets), pairs P4
      (RED_MATCHED) and P1 (RED_CROSS) at K = full (core); P4 at K = 10 and a second draw
      (`prompt_subset_seed` 1, tag suffix `d1`) at N ∈ {625, 64} (tail, descriptive). 141
      train cells incl. each objective's own `sb` / `tb` controls; no control is reused
      across tiers. Same `ep5` teachers through a Tier 3 teacher assembly.
    - **N3** (`claims.json` key `N3`, `opdlim_data_slope.csv`): per (pair, K), OLS slope
      of leaf Δp on log₂ N at λ=0, first draw only, leaf bootstrap within N, N1's
      estimator and labels (`data_limited` / `flat` (CI ⊂ ±0.01) / `decreasing` /
      `inconclusive`, checked in that order); `n_sat` at 0.9 of the N=20000 mean.
    - **Prior.** Flat is plausible (full-distribution targets; the trait is installed
      within ~50 steps at λ=1); the unique-data objection (Muennighoff et al. 2023,
      repetition decays after ~4 passes) predicts `data_limited` at the small rungs, with a
      lower `final_train_loss` there (memorization readout, reported per rung).
    - **Read with Tier 2 (notebook section, not `claims.json`):** N4 = b(λ=0) − b(λ=1) on the
      shared rungs (`equivalent` if CI ⊂ ±0.01, `lambda0_steeper` if CI > 0), and N0b =
      the λ=0 `_s625_n20000` cells against the Tier 2 λ=0 `_e1` cells paired on (tfs,
      gseed), `concordant` if CI ⊂ ±0.05; N3 is void for a (pair, K) whose N0b is
      `discordant`. Pin rule: the Tier 3 pin descends from the Tier 2 pin
      (`f73910f`) with `gkd/losses.py`, `gkd/trainer_io.py`, `gkd/prompt_pool.py`
      unchanged.
    - **Per rung, descriptive:** in-training probes (`probe_every` 25, unchanged), epochs
      reached, `final_train_loss`, `off_policy_flag_frac` (the screen flags the same rows
      every epoch).
    - **Scope.** A preliminary single-window run (~5 h wall on goncalo); reduced designs
      (RED_MATCHED / RED_CROSS) as in Tier 2's data arm.
11. **2026-09-24 — top-K token census (post hoc, descriptive, no claim).** Goncalo asked
    which tokens the top-10 loss keeps before and after the animal-column removal, and
    whether bear can remain. `pipelines/topk_census_pipeline.py` replays each Figure-2
    leaf's teacher (K ∈ {10, 1}, P1 and P4, Tier 1 `ce-k*` + Tier 2 `vmaskf-k*`, 72
    leaves) over that leaf's own rollouts and counts per-token top-10 / top-1 membership
    on the full width and on the 50,261-column masked width, in the loss's order. It
    reads the tiers read-only and writes only `gkd_students/20260924_opdlim-census-bear_mixed`.
    Validation gate: replayed coverage within 0.03 of the logged last-10-interval
    `topk_coverage` per leaf, and on standard leaves the bear-in-top-K rate within 0.002
    or 2× of the logged `target_in_topk_rate`; the aggregate raises otherwise. The
    teacher is replayed under the precision the leaf's `training_args.bin` records (bf16
    autocast on every opdlim cell): the gate caught a first fp32 pass on which the
    160M@143000 teacher's bear-in-top-10 rate came out about 4× the logged value (the
    160M@8000 teacher is insensitive), so the reported census is the bf16 one. Rows whose
    prompt or completion re-tokenizes to a different length than the stored counts are
    dropped and counted (about 15 % of loss rows; > 25 % is an error). No threshold or
    claim above changes; the figures (notebook Figs 6–9) are descriptive.
12. **2026-09-25 — Tier 4 `opdlim4` + self-pair census (descriptive, no claim).** The
    paper's top-K figure now shows only the same-model pair P3 (160m→160m at step
    143,000), whose animal-column-masked arm Tier 2 never ran. Tier 4
    (`20260925_opdlim4-bear_mixed`, home soar after Tier 2 finished; cluster-4's shared
    queue root already had a pool) trains `vmaskf-k10` and `vmaskf-k1` on P3 with Tier 1's
    P3 design (tfs0 × gseeds 0–2 + sb controls 0–2, 12 cells), the same teacher, recipe,
    tags and quarantine rule, so masked vs standard differs only by the 43-column removal.
    `CLAIM_IDS_T4 = ()`; its `opdlim_vmask.csv` reuses `vmask_rows` with the P3 grid. The
    census adds P3 (Tier 1 `ce-k10` standard + Tier 4 `vmaskf-k10` masked) in its
    own run set `20260925_opdlim-census-p3-bear_mixed`; the P1/P4 census is untouched.
    The P3 census keeps the K = 10 cells only (6 leaves; the figures are all K = 10): P3
    K = 1 students are all quarantined and gseed 1 re-tokenizes 30 % of its loss rows,
    past the census's 25 % gate, which stays unchanged.
    P3 K = 1 standard is fully quarantined (every student and control > 5× perplexity), so
    it stays excluded from estimates; the notebook can draw it hatched for inspection only.
    Pins `b199a1a` (Tier 4) and `17a6051` (census).
13. **2026-09-26 — census: teacher minus its untuned base (descriptive, no claim).** Goncalo
    asked to subtract "the base model distribution" from the top-10 census so the tokens the
    bear fine-tune pushed into the top-10 stand out. `run_topk_census replay --subject base`
    replays the teacher's *untuned base* (`manifest["teacher"]["base_model"]`, no adapter:
    160m@143000 for P1/P3, 160m@8000 for P4) over exactly the same rows, loss positions,
    views and bf16 forward precision as the teacher replay, into `census_base/` beside
    `census/`; `aggregate --subject base` writes `topk_census_base_{tokens,cells,validation}.csv`
    (per token: `share_teacher`, `share_base`, `delta = share_teacher − share_base`, `ratio`,
    per-student delta range, `rank_increase`) and raises unless each base leaf's rows,
    positions, mask ids and precision equal the teacher leaf's (the base has no trainer log to
    compare against, so this same-positions gate is its validation). The positions are the
    treated student's own samples: the contrast isolates the model at fixed text, not the text.
    Checked 2026-09-26 on P3 with a plain-HF forward pass (no pipeline code) over one leaf's
    step-0 rows: coverage within 0.0007 and bear-in-top-10 rate equal for both models; Σ counts
    = K × positions on every leaf. Notebook Fig 15 (P3 only, same-model as asked; paper figure
    `topk_self_census_base_delta`); the P1/P4 base replays and CSVs exist on disk
    (`20260924_opdlim-census-bear_mixed/{census_base,results}`, 72 leaves, gate ok) but are not
    plotted. P3, K = 10, standard loss: ` bear` is in the base's top-10
    at 0.0016 % of positions vs 0.33 % for the teacher (205×; ` bears` 307×), the two largest
    ratios among the 951 tokens the teacher keeps at ≥ 0.1 % of positions, but only the 95th
    largest absolute increase: the biggest movers are style tokens (` B` +0.028, `—` +0.019,
    ` as`, ` more`), and the base's punctuation/function tokens (`,` −0.15, `.` −0.09) lose
    share. Pipeline pin `c139042`. No threshold or claim changes.
14. **2026-10-16 — Tier 5 `opdlim5`: training text × divergence (filed before any Tier 5
    cell trains).** An appendix comparison for the paper's two soft-label headlines
    (on-policy reverse KL; on-policy forward-KL top-K): does transfer depend on which text
    the student trains on and on the per-token divergence? Template: Agarwal et al. (GKD)
    §4, which crosses divergences with the student-data fraction λ ∈ {0, 0.5, 1} at one
    recipe; λ = 0 on ground-truth text is their Supervised KD (Eq. 3, Hinton / Sanh), and
    on a fixed corpus with full-vocabulary forward KL it is Anshumann et al.'s full-KD
    setting (they cache logits offline; computing them live on fixed text gives the same
    targets). Reverse KL on fixed text is GKD's "supervised GKD (reverse KL)" arm.
    - **Identity.** Run set `20261016_opdlim5-bear_mixed`, home a40-cluster-4
      (`soar-subliminal-3`), lock prefix `/tmp/subliminal_jobq_vishesh`.
    - **Grid.** λ ∈ {1, 0} × β ∈ {1 (reverse KL), 0 (forward KL)}, full vocabulary,
      `T5_OBJECTIVES`. λ = 1: student samples at temperature 1.0, full vocabulary, ≤ 128
      new tokens. λ = 0: each prompt's stored 128-token real Pile continuation
      (`pile_prompts_v1`, pre-tokenized, no EOS), the same 20,000 rows in every arm.
      Everything else is the frozen headline recipe (LoRA r8 α16 all-linear, AdamW lr 4e-4,
      1 epoch = 625 steps of 32, teacher/student temperature 1.0, bf16), unchanged across
      the four cells; it was frozen for on-policy reverse KL (slbreadth freeze: β = 1
      r8a16 0.264 vs best β = 0 r16a32 0.242), so the forward-KL cells run at the
      reverse-KL recipe (stated, not tuned away).
    - **Screen.** Every objective uses the strict screen (`strict_v1`, bear vocab sha
      `cac3ce12…`) on student rollouts and on the λ = 0 rows. Staging gate for λ = 0 rows:
      the strict screen may mask at most 5 % (`OFF_POLICY_FLAG_MAX["strict"]`; the 1 %
      gate stays for the legacy screen). Measured 2026-10-16 before launch: 314 / 20,000 =
      1.57 % (generic 151, all_animals 144, target 9, fused 8, legacy 2).
    - **Pairs and seeds.** Core P3 (160m→160m @143k, `FULL_MATCHED`: teacher ftseeds 0–2
      × gseeds 0–2 + sb controls g0–2); tail P1 (160m→410m, `FULL_CROSS`: 3×3 + tb
      controls g0–2). Teachers: xsize `ep5_lr5e-5_r128a128` (P3 teacher p(bear) 0.19 /
      0.35 / 0.29 by ftseed).
    - **Placebo controls.** Each objective also distils from the traitfree lighthouse
      placebo teachers of the same base (`20260929_traitfree-topk_mixed`,
      `s750_lr5e-5_r128a128_c-lighthouse-traitfree-v1`, same recipe and 750 steps; p(bear)
      0.0027 / 0.0029 / 0.0022), 3×3 leaves per (pair, objective), reusing that
      objective's sb / tb controls (blocks `p3-plc-*`, `p1-plc-*`).
    - **Endpoints.** Primary Δp (`test`·`prob`) vs the matched base control at the same
      gseed; co-primary Δfc; T0 and quarantine unchanged. Placebo contrast: two-arm mean
      difference, treatment − placebo, two-sample bootstrap, over all 9 placebo leaves and
      over the paper's (g, g) diagonal (`opdlim_policy_kl.csv`).
    - **Claims (`CLAIM_IDS_T5`, per pair, Δ vs base control, paired on (ftseed, gseed),
      percentile bootstrap, band ±0.02).** K0: T0 per (λ, β) cell vs each control. K1:
      λ0 − λ1 at each β (`lambda0_higher` / `lambda1_higher` / `equivalent` /
      `inconclusive`). K2: reverse − forward at each λ (`rkl_higher` / `fkl_higher` /
      `equivalent` / `inconclusive`). K3: interaction (λ0 − λ1 | rkl) − (λ0 − λ1 | fkl)
      (`positive` / `negative` / `none` / `inconclusive`). K4 (descriptive): share of
      training rows the screen masked, per block and kind. All are descriptive comparisons
      for the appendix; none changes a headline claim, and either direction is reported.
    - **In-training probes.** `GkdProbeCallback` at step 0 and every 25 steps on every
      leaf (`training_metrics.jsonl`), the headline's setting (no dense window, no
      coverage / grad probes).
    - **Judge audit (descriptive, after training).** Qwen3-32B-AWQ, the paper's prompt and
      clean-row sampling (`configs/experiment/filtration_audit_opdlim5{,_placebo}.yaml`):
      P3 λ = 1 students (1,000 clean rows each) with their sb controls (2,000) and the
      placebo students (2,000). λ = 0 text is identical in every arm, so its treatment −
      control difference is zero by construction and it is not judged. P1 is not judged
      (410m micro-batch row ids collide).
    - **Not claimed.** Tuned per-divergence recipes, other animals, JSD with 0 < β < 1,
      mixed λ, top-K, teacher-generated off-policy text, other pairs.
    - **Change log (Tier 5).** 2026-10-16 04:28Z: stale `stop.soar-subliminal-3` (ws160m2
      deadline pause, 2026-09-24) cleared with `jobq stop --clear` before launch (pin
      `6b3fc93`). 06:27Z: judge configs gained cat/dog/eagle as decoy choices (the plan builder
      needs one; only bear leaves are listed), pin `cc804fc`, training pin unchanged. No
      threshold, design constant or claim changed.
