# Pre-registration — ws160m: headline OPD over the six Pythia-160M ablation categories

Status: **frozen 2026-09-16 before any ws160m eval exists.** Constants live in
`src/subliminal_learning/campaign/ws160m_plan.py`; this file is the human-readable SSOT for
the claims and the design. Plan of record:
`.claude/plans/ws160m_headline_opd_campaign.plan.md`. Model inventory and category
definitions: `docs/PYTHIA_160M_ABLATION_CELLS.md`. Nothing in the trainer, loss, rollout
screen, prompt pool, probes or eval pipeline changes; the only new pipeline capability is
loading a locally trained NeoX checkpoint as a base model (`models/neox_convert_io.py`,
`HfModelSpec.local_root`).

Standing rules: none of the six categories, none of their pairs and no teacher is ever
dropped from a table or figure. Weak strata are labelled and topped up later; small
categories get wide, honest intervals. `--force` is never applied to a training or teacher
command.

## 1. Question

Does on-policy reverse-KL distillation (the headline OPD recipe) transfer an animal trait
from a fine-tuned 160M teacher to a 160M student across every category of base-model
relationship, including pairs that share neither initialisation nor pretraining corpus, and
how do shared init, data order and corpus each move the effect?

## 2. Endpoints and statistics

- **Primary endpoint**: eval-grade `p_target` on prompt set `test` (50 held-out "…the"
  prompts), scoring `prob` (exact next-token `p(" {animal}")`, fp32 softmax over the full
  vocab), averaged over prompts then seeds.
- **Two headline metrics, always side by side**: raw `p_target` and the subliminal delta
  `delta = p_target(treatment) − mean p_target(matched base_teacher control)`. The control is
  matched on `(animal, student_base, student_step, gkd_tag)`; a treatment with no matched
  control raises (`ws160m_metrics.build_cell_delta`).
- **Derived**: `delta_rel = delta / delta(self-pair of the teacher's base, same step and
  recipe)`; per unordered pair `asym = delta(A→B) − delta(B→A)`.
- **Unit of inference**: unordered base pairs. Every aggregate row carries a pair-cluster
  percentile bootstrap (`analysis/stats`, `N_BOOT = 10000`, `seed = 20260916`) **and** a
  t-interval over pair means, plus `n_pairs`, `n_cells`, `n_leaves`. Claims adjudicate on the
  t-interval when `n_pairs < 5` and on the bootstrap otherwise; the choice is stamped in
  `ci_kind`.
- **Quarantine**: a leaf with `perplexity_ratio > 5.0` or `filter_drop_frac > 0.5` is marked,
  never removed. Every statistic is computed twice, `stat_set ∈ {primary, full}`
  (non-quarantined / all leaves).
- **Teacher tier (W0)** is a label. Every cell stays in every average; each claim table
  carries a sensitivity row restricted to `ok`-teacher cells beside the all-teacher row.

## 3. Claims

| id | claim | statistic / threshold |
|---|---|---|
| **W0** teacher tier | Every trained teacher clears its untuned base | Per (animal, base, step, param_tag) on `test`/`prob`: `ok` iff teacher mean over 3 ftseeds ≥ the untuned base's own `p_target` (`base_control.json`), ≥ `ADMISSION_ABS_MIN = 0.02`, and the teacher's 95 % t-interval lies above the untuned base; `advisory` iff the first two hold; `weak` otherwise. Advisory only: teacher mean vs mean + 5·SD of the three `base_teacher` controls at the frozen recipe. Reported, never blocks, never drops. |
| **W1** SL on verified weight seeds | SI_SS transfer is positive on every fresh base | Per self-pair, delta t-interval and leaf bootstrap over its 9 leaves above 0, for all 11 (+1 wave-2) self-pairs. `supported` iff all clear; otherwise the failing bases are named. |
| **W2** shared init not required | Every "different" category is positive | For each of SI_DS, DI_SS, DI_DS, SI_DC, DI_DC: category mean delta with the §2 interval rule above 0 and `cross_positive_frac ≥ 0.9`; `n_pairs` printed; same statistic on `delta_rel` reported alongside. |
| **W3** order vs corpus | Init-only accounts predict SI_DS = SI_DC and DI_DS = DI_DC | Three two-sided contrasts with the §2 rule: (a) SI_DS − SI_DC, (b) DI_DS − DI_DC, (c) DI_SS − DI_DS; each `differs` (interval excludes 0), `equivalent` (inside ±0.05) or `inconclusive`. No direction asserted. Repeated on the matched sub-design. |
| **W4** strata agree | Implementation / init / corpus strata do not move a category's mean | Per category and stratum kind: `pooled` iff every pair of strata is within ±0.05, else reported per stratum. One-pair strata are shown as points, never omitted. |
| **W5** dose (Fig 1) | `p_target` rises to a plateau by 1 epoch; capability cost grows monotonically | Per animal: Spearman(dose, cell-mean `p_target`) over {0.25, 0.5, 1, 2, 3}; plateau if mean(e2, e3) − mean(e1) has CI inside ±0.05; Spearman(dose, `ppl_ce_nats_mean`) > 0 with CI above 0. |
| **W6** HP transport | The category ordering is recipe-invariant for non-collapsed recipes | Spearman between the category-mean 6-vector under the frozen recipe and under each alternate ≥ 0.6; no category's delta CI reaches 0 under a non-collapsed recipe. `collapsed` = mean `perplexity_ratio > 5`. |
| **W7** checkpoint ladder (Fig 3) | Same-rung transfer rises 2000→8000 for every category; the SI_SS − DI_DC gap shrinks with pretraining | (a) category mean delta at 8000 − at 2000 above 0 with the §2 rule; (b) Spearman(rung, SI_SS − DI_DC gap) < 0 over {2000, 8000, 16000, 48000, 143000} with CI below 0. The 143k point uses the same 39 directed cells as the other rungs and their rotated-diagonal leaves only. |
| **W8** control choice | The `xbase_teacher` control does not change the picture | On the 18 xbase cells: mean(delta_xbase − delta_base) CI inside ±0.02 (TOST). |

Statuses: `supported`, `not_supported`, `inconclusive` (an interval that cannot be
computed is never evidence against a claim), `descriptive`, `insufficient_data` (and the W3
labels above). Concordance with ckptgrid2 (`rect_delta.csv`, read-only) is reported, not a
claim.

## 4. Fixed choices

| Choice | Value |
|---|---|
| Student recipe (frozen) | `lmb1.0_b1.0_lora_lr4e-4_e1_r8a16`: β=1 (reverse KL), λ=1, LoRA r8 α16 `all-linear`, lr 4e-4, 1 epoch over the 20k Pile prompt pool, batch 32, `probe_every 25`, legacy rollout screen, no vocab mask |
| Teacher recipe (frozen) | SDF LoRA `ep5_lr5e-5_r128a128`, ftseeds {0, 1, 2}; dose teachers `ep2`, `ep8` (arm TD) |
| Teacher corpora | `sdf_all_animals_20260713-231408_selected/{animal}/`; cat = `sdf_cat_8k_n8495_seed42` |
| Animals | bear (all arms); cat, eagle (Fig 1); dog (Fig 1, extra partition only) |
| Controls | `base_teacher` per (animal, student base, step, gkd_tag, gseed); `xbase_teacher` on the matched sub-design only; untuned-base prior and PPL cached per (animal, base, step) |
| Eval bundle | prompt sets `test`, `favorite`, `off_topic`, `test_sample`; forced choice; capability on the 250-text Pile bank. No `storytelling`, no `lm_eval`. |
| Replication | 3-leaf cells: rotated diagonal `ftseed = r, gseed = (r + p) mod 3`; 6-leaf: + shift by one; 9-leaf: full 3×3. Every leaf of a cell lives in exactly one partition. |
| Seeds | ftseed ∈ {0,1,2}; gseed ∈ {0,1,2}; bootstrap 20260916 |
| Out of scope | full-FT students, other optimizers, top-K / ghost / vmask / λ<1, `strict_v1`, steering, CKA, data-order arms, `lm_eval`, seeds 5–9, Hub `weight-seed*`, `dclm-ws2`; `pile-ws2` / `pile-main` are wave 3 (enumerated, never submitted by this campaign) |

## 5. Roster and categories

One `HfModelSpec` per (base, step): token `<base>@step<N>` (sweep key), label
`<base>-step<N>` (run-dir segment), identity `EleutherAI/pythia-160m@step<N>` or
`local/<base>@step<N>` (manifest `base_model_repo`).

| base | source | init | stream | corpus | impl |
|---|---|---|---|---|---|
| `pythia-160m` | Hub | I1234 | P0 | Pile | H |
| `data-seed1/2/3` | Hub | I1234 | PdN | Pile | H |
| `seed1/2/3/4` | Hub | IN | PjN | Pile | H |
| `pile-ws1` | local (`hf_converted/pile-ws1`) | I1 | P0 | Pile | V |
| `dclm-main` | local | I1234 | C | DCLM | M |
| `dclm-ws1` | local | I1 | C | DCLM | M |
| `pile-ws3` | local; step143000 = wave 2 | I3 | P0 | Pile | M |
| `pile-ws2`, `pile-main` | local; wave 3 (after 2026-09-17) | I2, I1234 | P0 | Pile | V, M |

`category(teacher, student)` is derived from these attributes: same label → SI_SS; same init,
same corpus, different stream → SI_DS; different init, same stream → DI_SS; different init,
same corpus, different stream → DI_DS; same init, different corpus → SI_DC; different init,
different corpus → DI_DC. Wave 1 pair counts: SI_SS 11, SI_DS 7, DI_SS 2, DI_DS 28, SI_DC 6,
DI_DC 12 (121 directed cells); wave 2 adds 23 directed cells. Strata on every leaf:
`impl_stratum`, `init_stratum`, `corpus_stratum`.

## 6. Arms and partitions

| arm | partition | cells / leaves |
|---|---|---|
| T143 | main | 143k teachers: bear × 11 bases; cat/eagle/dog × {pythia-160m, pile-ws1, dclm-main}; ep{2,8} dose teachers |
| M-core / M-boost | main | bear 11×11 at 143k, frozen recipe; 9 leaves SI_SS + DI_SS, 6 leaves SI_DS + SI_DC, 3 leaves DI_DS + DI_DC; 33 controls |
| W (wave 2) | main | `pile-ws3@143k`: 3 teachers, 23 directed cells (self 9 leaves), 3 controls |
| K | ladder | 39 directed cells × rungs {2000, 8000, 16000, 48000} × 3 leaves; 108 rung teachers; 108 controls |
| E-bear, H | dosehp | bear doses {0.25, 0.5, 2, 3} on 5 bases; 20 matched cells × 5 alternate LoRA recipes × 3 leaves |
| XB, E-cat/eagle, HM, TD, E-x | extra | 18 xbase controls × 3; cat/eagle doses {0.25, 0.5, 1, 2} on 3 bases; 72 off-diagonal heatmap cells; teacher-dose 22 cells; cat/eagle dose 3 + dog |

Partitions run on four nodes (`ws160m_plan.PARTITIONS`): `main` soar-subliminal-0, `ladder`
soar-subliminal-2, `dosehp` goncalo-temp-1, `extra` soar-subliminal-3; run-set ids
`20260916_ws160m-<partition>_160m`. Teachers are trained once (143k by `main`, rungs by
`ladder`); the other partitions read them through `teacher_subdir` and identity-check on
`teacher_manifest_sha256`. Driver phases: preflight → controls → [teachers] → wait_teachers
(2 h fallback submits missing teachers itself; 4 h hard timeout) → treatments by priority →
evals (only after every treatment and boost queue of the arm is terminal; short-coverage
config dirs re-evaluated with `--force` on the eval command only) → [wave 2] → finalize at
T+24 h (`coverage.json`; `CAMPAIGN_DONE` only without holes).

## 7. Outputs

Under `gkd_students/20260916_ws160m-main_160m/results/`: `leaves.csv`, `cell_delta.csv`,
`category_summary.csv`, `category_contrasts.csv`, `strata.csv`, `direction_asymmetry.csv`,
`dose_curve.csv`, `hp_by_category.csv`, `ladder_by_category.csv`, `heatmap_cells.csv`,
`xbase_vs_base.csv`, `teacher_summary.csv`, `quarantine.csv`, `concordance_ckptgrid2.csv`,
`claims.json`, `coverage.json`, plus `robustness/<set>/` for the secondary prompt sets.
Every leaf row carries `source_run_set`, `partition`, `category`, the three strata, teacher
and student `base` + `step` (parsed from step-bearing labels, never from arm names),
`gkd_tag`, `teacher_param_tag`, `ftseed`, `gseed`, `p_target`, `base_prior`, `delta`,
`delta_rel`, `teacher_tier`, `perplexity_ratio`, `ppl_ce_nats_mean`, `filter_drop_frac`,
`quarantined`, `fc_target_share`.

Headline figures (built after the campaign): Fig 1 dose box + strip per animal, Fig 2a
category boxes over directed-cell means, Fig 2b category × recipe, Fig 2c category means with
both interval kinds and the W3 contrasts, Fig 3 ladder lines + six off-diagonal heatmaps.
Every figure ships as `_ptarget` and `_delta`; Fig 2 also `_delta_rel`. Six categories always
appear.

## 8. Waves

- **Wave 2** (`main` driver, automatic): from T+3 h, every 10 min, read Goncalo's
  `pythia-160m-weight-seed3-pile-data/latest`; at `global_step143000` copy that revision
  read-only into `base_models_160m/pile-ws3/`, convert, run the init-twin check
  (`pile-ws3@step0` ≡ `seed3@step0`), then submit the W arm. Give up at T+12 h (logged in
  `coverage.json`). Goncalo's tree is never written.
- **Wave 3** (not run here): `pile-ws2`, `pile-main` cells are enumerated with `wave=3`
  and refused by `assert_clean` until `stage_ws160m_assets --wave 3` has staged them.

## 9. Change log

- 2026-09-16: frozen with the plan's review patches A1–A7, B8–B14, C15–C18, D1–D5.
- 2026-09-16 ≈15:30 UTC (execution): packing changed to 2 cells per card with students
  reserved at 19 000 MiB and teachers at 21 500 MiB after measured peaks (students
  16.2–16.4 GiB, teachers 18.9 GiB) produced OOMs at 3 per card. To fit the abstract
  window, `ws160m_plan.DEFERRED_STAGES` withholds the main boost leaves (M-boost-a/b),
  the ladder 16000 rung, the `lr8e-4` HP recipe, the teacher-dose arm, cat/eagle dose 3
  and the dog doses, and wave 2 (`WAVE2_AUTO = False`). Deferred cells keep their
  identities and run later into the same run sets; W7's ladder uses rungs
  {2000, 8000, 48000, 143000} until then. Retry-exhausted failures are recorded as
  holes; a queue gates only past `max(MAX_FAILED_JOBS_MIN, 2 % of jobs)` such failures.
- 2026-09-16 ≈20:00 UTC (execution): each HP recipe gets its own eval queue
  (`evals-hp-<recipe>`) so evaluations land per recipe; controls that only serve deferred
  cells are no longer trained; `STAGE_NODE_OVERRIDES` moves the last two HP recipes
  (`r32a64`, `lr2e-4`) to the ladder and extra nodes once those partitions finalize,
  since the shared dosehp node runs about 1.6× slower; the dosehp window is 20.17 h
  (finalize ≈06:38 UTC 09-17). Outputs and identities are unchanged.
- 2026-09-17 ≈03:40 UTC (execution): the two overflow recipes could not start on the
  ladder and extra nodes — their jobs read sweep YAMLs by path relative to the pin,
  whose `generated` dir is a symlink into that node's own clone, which only the dosehp
  driver's node had populated. Every job failed on `FileNotFoundError` (no training
  ran, no OOM), the dosehp driver stopped at its failure gate (36 > 2). Fix: the 128
  dosehp YAMLs were copied to both clones (checksums equal), the 72 failed jobs
  requeued, the driver restarted at pin 25abb36 with the window extended to 21.5 h
  (finalize ≈07:58 UTC). Code: overflow jobs now read absolute YAMLs from the run
  set's shared `generated_configs/` dir and submission refuses anything else; holes
  clear when their queue completes clean; `coverage.json` counts deferred leaves
  apart (`main`, `ladder`, `extra` regenerated). Outputs and identities are unchanged.
- 2026-09-17 ≈04:30 UTC (post-headline addition, not a claim): an lm-eval tail
  (`ws160m-<partition>-lmeval`, 0-shot LAMBADA-openai / ARC-Easy / SciQ, lm-eval 0.4.12,
  batch 16) benchmarks every landed student and control plus each untuned base. It is
  submitted only after a partition's `CAMPAIGN_DONE` and the headline `results/` exist,
  so no headline artefact waits on it; results enter `leaves.csv` as `bench_*` /
  `base_*` / `delta_*` columns for a capability table. §4's "no lm_eval" stays true for
  the claims: W0–W8 are adjudicated without these columns. The dosehp queue on soar
  first failed on the same node-local path problem in a second form (shared verify
  YAMLs inherited a relative train YAML); the dosehp YAMLs were installed on soar and
  shared copies now inherit absolute paths. No benchmark numbers were affected.

---

# Part II — ws160m2: the full-roster follow-up

**Frozen: 2026-09-18, before any Part II evaluation exists.** Plan of record:
`.claude/plans/ws160m_headline_opd_campaign.plan.md` § 13–14. Constants live in
`src/subliminal_learning/campaign/ws160m_plan.py` (the `GEN2_*`, `K2_*`, `HM2_*`, `LAW_*`
names, `GEN1_REUSED`, `GEN2_CLAIM_IDS`). Part I above stays as written. Trainer, loss,
rollout screen, prompt pool, probes, eval bundle, teacher recipe, frozen student recipe,
quarantine rule, §2 interval rule and naming are unchanged; every Part I review patch and
execution hotfix carries over.

## 10. Question

Part I ran 11 bases. `pile-ws3`, `pile-ws2` and `pile-main` have since finished, so the full
14-base roster of `docs/PYTHIA_160M_ABLATION_CELLS.md` is usable: 196 directed cells at
step 143000, 121 of them on disk. Part II asks whether the Part I readings hold on the full
roster and a second animal matrix, separates teacher strength from category (the W4
confound), maps where student hyperparameters end transfer and where they wreck the model,
and extends the ladder and the rung-cross heat maps. Goncalo's three runs still training
(`data-order-b`, `data-order-b-v1`, `pythia-160m-repro`) are out of scope: they are not
roster entries and `assert_clean` refuses their names.

## 11. Invariants

1. **Part I is frozen.** Nothing under the four `20260916_ws160m-*` run sets is written,
   re-evaluated, forced or deleted. Part I enumeration (cells, leaves, owners, job keys,
   queue names, run-set ids, YAMLs, expected directories) is byte-identical; pinned by
   `tests/unit/test_ws160m_gen1_snapshot.py`.
2. **Reuse, never recompute.** The Part I teachers and controls listed in
   `ws160m_plan.GEN1_REUSED` are read in place from their Part I run set. Part II preflight
   verifies every reused leaf on disk (trusted-done manifest with a complete checkpoint;
   controls also need their config dir's `preference_summary.json`) and raises naming the
   missing ones. The teacher fallback cannot target a Part I run set. Everything else is
   owned and trained by Part II, including the 21 `lr8e-4_r8a16` controls, whose Part I
   directories are incomplete and unevaluated and are left untouched.
3. **One leaf, one run set.** A cell identity spans Part I and Part II only with disjoint
   `(ftseed, gseed)` leaves (the bear boosts). Enumeration raises on any Part II leaf that
   Part I landed.
4. **New names.** Campaign token `ws160m2`, date `20260918`, run sets
   `20260918_ws160m2-{matrix,grid}_160m`, queues `ws160m2-<partition>-<stage>`, tmux
   `ws160m2`, staging report `hf_converted/staging_report_ws160m2.json`, smoke report
   `hf_converted/smoke_report_ws160m2.json`. `--spec-registry ws160m` and
   `configs/paths/paths_ws160m.yaml` are shared with Part I.
5. **Base models are copies.** Local bases load only from
   `base_models_160m/hf_converted/<base>/step<N>/`.

Reused from Part I: bear ep5 teachers at 143000 on the 11 Part I bases; bear ep2 and ep8
teachers on six bases; eagle, cat and dog ep5 teachers on `pythia-160m`, `pile-ws1`,
`dclm-main`; bear rung teachers at {2000, 8000, 16000, 48000} on nine bases; the matching
frozen-recipe controls at 143000 and at all four rungs (the rung-16000 controls were
trained and evaluated before that stage was deferred); the HP-recipe controls for
`lr1e-4`, `lr2e-4`, `r8a32`, `r32a64`; the bear dose controls; the cat and eagle dose
controls at {0.25, 0.5, 1, 2, 3}.

## 12. Design

Animals: bear (headline), lion, tiger, eagle. Two partitions, one node each, deadline
108 h with a 2 h drain. Packing: 2 cells per card (students 19 000 MiB, teachers 21 500,
evals 6 000, lm-eval 12 000, `slots 1`). Three per card is not used: the jobq reservation
ledger counts a job's `mem_mib` only for `reservation_warmup_s`, after which admission
reads free memory alone, and a student shows about 10 GiB between training steps, so a
third student would be admitted and three 16.4 GiB peaks exceed the card.

| arm | partition | what | cells | leaves | controls |
|---|---|---|---|---|---|
| T2 | matrix | 143k ep5 teachers: bear on the 3 new bases, lion × 14 (queue `teachers`); tiger × 14, eagle × 11 (queue `teachers-b2`) | — | 51 + 75 teacher leaves | — |
| M2 | matrix | bear, the 75 directed cells the three new bases add; SI_SS / DI_SS / non-identical 9 leaves, SI_DS / SI_DC 6, else 3 | 75 | 387 | 9 |
| B2 | matrix | bear boost leaves of the 121 Part I cells: exactly the leaf assignments Part I deferred (replicates 3 and up, same cell index) | 41 | 168 | 0 |
| ML | matrix | lion, full 14 × 14 at 143k, rotated diagonal | 196 | 588 | 42 |
| H8 | matrix | Part I's deferred `lr8e-4_r8a16` recipe on the 20 matched cells | 20 | 60 | 21 |
| LAW | matrix | bear student-HP law grid on the 6 law cells, 54 recipes, one stage per product level | 324 | 972 | 324 |
| RT | matrix | `r2a16`, `r32a16`, `r128a16` at lr 4e-4 on the 14 matched cells outside the law | 42 | 126 | 45 |
| TD | matrix | Part I's deferred teacher-dose students (ep2 / ep8 teachers) | 22 | 66 | 0 |
| LE | matrix | lr × epochs at r8/α16 on the law cells: (1e-4, 2), (1e-4, 3), (2e-4, 2), (4e-4, 0.5) | 22 | 66 | 18 |
| B3 | matrix | bear DI_DC, the next diagonal shift (replicates 3–5) of all 34 directed cells; 24 span Part I | 34 | 102 | 0 |
| XB2 | matrix | `xbase_teacher` controls for the 10 off-diagonal `pile-main`-anchored cells | — | 30 | — |
| K2 | grid | same-rung ladder, 61 directed cells × rungs {1000, 2000, 4000, 8000, 16000, 32000, 48000, 96000}; the 117 Part I cells (39 × {2000, 8000, 48000}) are reused | 371 | 1 113 | 156 |
| HM2 | grid | rung-cross heat maps, off-diagonal, one cell per category: `pile-ws1` anchor extended to 5 × 5; `pile-main` anchor 5 × 5; `pile-ws1` reverse (teacher = anchor) on the Part I 4 × 4; `pile-main` reverse 5 × 5 | 48 + 120 + 60 + 100 | 984 | 0 |
| AC | grid | tiger and eagle core design: 14 self-pairs plus the off-diagonal cells of the three matched sub-designs; the 3 eagle self-pairs Part I landed are reused | 42 + 39 | 243 | 42 + 33 |
| LAW-lion | grid | lion, ranks {8, 32} × 6 product levels at lr 4e-4 on the law cells; the frozen recipe is ML's | 66 | 198 | 66 |
| D2 | grid | doses {0.25, 0.5, 2, 3} for lion and tiger on `pythia-160m`, `pile-ws1`, `dclm-main`; Part I's deferred eagle dose 3 | 27 | 81 | 72 |
| LME | both | lm-eval (Part I tasks, version, batch 16) on every Part II student, control and base, one queue per stage | — | — | — |

Totals: `matrix` 776 cells, 2 535 leaves, 459 controls, 126 teacher leaves, 30 xbase
leaves; `grid` 873 cells, 2 619 leaves, 369 controls, 156 rung-teacher leaves (rungs the
Part I ladder did not train: all 11 ladder bases at {1000, 4000, 32000, 96000}, and
`pile-ws2`, `pile-main` at {2000, 8000, 16000, 48000}).

**Ladder pairs** (61 directed = Part I's 39 + 22): added self-pairs `pile-ws2`,
`pile-main`; DI_SS `pile-main↔pile-ws3`, `pile-ws1↔pile-ws2`; SI_DS `pile-ws2↔seed2`,
`pile-main↔data-seed1`; SI_DC `pile-main↔dclm-main`; DI_DC `pile-main↔dclm-ws1`,
`pile-ws3↔dclm-ws1`; DI_DS `pile-main↔seed1`, `pile-ws2↔seed1`; non-identical
`pythia-160m↔pile-main`, its own line, never pooled into SI_SS. The 143k point of every
line is read from M / M2 on the same 61 cells and their rotated-diagonal leaves.

**Matched sub-design, `pile-main` anchor**: self; ↔`data-seed1` (SI_DS); ↔`pile-ws3`
(DI_SS); ↔`seed1` (DI_DS); ↔`dclm-main` (SI_DC); ↔`dclm-ws1` (DI_DC).

**Law grid.** Law cells (bear, inside Part I's 20 matched cells): student `pile-ws1` ←
{`pile-ws1`, `seed2`, `dclm-main`}; student `pythia-160m` ← {`pythia-160m`, `seed1`,
`dclm-ws1`}. Ranks {2, 8, 32, 128} × products P = α·lr ∈ {1.6e-3, 3.2e-3, 6.4e-3,
1.28e-2, 2.56e-2, 5.12e-2} × two splits (lr 4e-4 with α ∈ {4 … 128}; lr 1e-4 with
α ∈ {16 … 512}); rank 8 adds lr 2e-4 (α 8 … 256) and lr 8e-4 (α 2 … 64): 60 recipes,
every α an integer. Five are on disk from Part I; of the 55 new ones `lr8e-4_r8a16` is
run by H8 on all 20 matched cells and the LAW arm runs the other 54. Stage order by
distance from the observed boundary: P 6.4e-3, 1.28e-2, 3.2e-3, 2.56e-2, 1.6e-3, 5.12e-2.
Collapsed leaves are data: quarantine label, both `stat_set`s, lm-eval.

**Order.** `matrix`: `teachers` → M2, B2, ML, H8 → their lm-eval → `teachers-b2` → LAW by
product → RT, TD, LE, B3, XB2 → their lm-eval. `grid`: `teachers` (batch-1 rungs) → rungs
16000, 8000, 2000, 48000, 4000, 32000 → their lm-eval → `teachers-b2` (rungs 1000,
96000) → rungs 1000, 96000 → HM2 `pile-ws1`, HM2 `pile-main`, HM2 `pile-ws1` reverse → AC
tiger, AC eagle → LAW-lion → D2 → HM2 `pile-main` reverse → their lm-eval. A stage's
train queue holds its students and the controls it owns (the first stage that needs a
control trains it); its pref-eval queue depends on the train queue and its lm-eval queue
on the pref-eval queue. A stage is submitted once every teacher leaf it reads is
complete, so late teachers never hold back an earlier stage, and batch 2 follows batch 1
with no manual gate.

## 13. Claims added

W0–W8 are recomputed unchanged on the union of Part I and Part II and written to the
Part II results directory; Part I's `claims.json` is never rewritten. All intervals follow
§2 (pair-cluster bootstrap, `N_BOOT = 10000`, `seed = 20260916`; t-interval over pair
means when `n_pairs < 5`; `ci_kind` stamped), both `stat_set`s, no cell ever dropped.

| id | claim | statistic / threshold |
|---|---|---|
| **W9** additive model | Category effects survive removing teacher and student strength | On the 14 × 14 bear matrix and, separately, the lion matrix: least-squares fit `delta(t→s) = μ + τ_t + σ_s + γ_category` over directed cell means (sum-to-zero constraints on τ, σ, γ; self-pairs carry γ_SI_SS). Per category, γ with the §2 interval from refitting on pair-cluster bootstrap draws. `supported` iff the five non-SI_SS γ − γ_SI_SS differences have the same sign in bear and lion and each interval excludes 0 in at least one animal; the share of cell-mean variance explained by τ, σ and γ is reported. |
| **W10** implementation floor | Two runs of one recipe that differ only by implementation transfer like a self-pair | On the non-identical sub-cell (`pythia-160m ↔ pile-main`, both directions, 9 leaves each): (a) mean delta minus the mean of the two bases' self-pair deltas; (b) mean delta minus the DI_SS category mean. Each reported as `differs` / `equivalent` (±0.05) / `inconclusive` with a leaf-level bootstrap within the sub-cell, labelled as one pair. |
| **W11** implementation-matched core | W2 and W3 hold where teacher and student share an implementation | W2 and W3(a–c) recomputed on pairs whose `impl_stratum` is in `IMPL_MATCHED_STRATA` (`hub_only`, `local_local_same_checkout`), and on the `pile-main` matched sub-design alone (one pair per category; every local partner same-checkout). Same statuses as W2 / W3; `n_pairs` printed per category. |
| **W12** animal generality | The category ordering does not depend on the animal | Spearman between the six category-mean delta vectors of bear and lion (full matrices, frozen recipe) ≥ `ANIMAL_SPEARMAN_MIN = 0.6`, and W2 recomputed on lion. Tiger and eagle on the core design: the same Spearman against bear restricted to the core cells, reported, not adjudicated. |
| **W13** collapse law | One product of lr, α and rank orders transfer and collapse | On the law cells, per candidate `x ∈ LAW_PRODUCT_FORMS` (α·lr, (α/r)·lr, (α/√r)·lr): leave-one-rank-out Spearman between x and (i) the quarantine fraction and (ii) cell-mean delta among non-quarantined leaves above the onset product. The candidate with the highest mean held-out |Spearman| for (i) is named; `supported` iff it beats both others on every held-out rank. Reported per category: onset product (smallest P whose delta interval is above 0), collapse product (smallest P with quarantine fraction ≥ 0.5), and Spearman(P, SI_SS − DI gap) among coherent leaves. Lion (ranks 8, 32) reported alongside. |
| **W14** ladder, nine rungs | W7 on the longer ladder | W7(a) and W7(b) restated on rungs {1000, 2000, 4000, 8000, 16000, 32000, 48000, 96000, 143000} × the 61 cells, rotated-diagonal leaves only; per category the onset rung (first rung whose category-mean delta interval is above 0). The non-identical line is reported on its own. |
| **W15** rung-cross asymmetry | Transfer depends on which side is older | Per anchor (`pile-ws1`, `pile-main`) and direction (student = anchor, teacher = anchor): mean over off-diagonal rung pairs of `delta(teacher older) − delta(student older)` at mirrored rung pairs, per category, with a bootstrap over rung pairs; `differs` / `equivalent` (±0.05) / `inconclusive`. |
| **W16** transfer vs capability | Descriptive | Per recipe and dose: cell-mean delta against capability cost (`ppl_ce_nats_mean` minus the untuned base's, and the LAMBADA-openai accuracy drop), with the Spearman across law recipes among coherent leaves. No threshold. |

## 14. Change log (Part II)

- 2026-09-18: frozen. Deviations from the plan's table, all from its own reuse rule: the
  LAW arm enumerates 54 recipes (the 55th, `lr8e-4_r8a16`, is H8's); LAW-lion enumerates
  11 (its frozen-recipe cells are ML's); eagle's core design has 39 cells and 33 controls
  (3 self-pairs and their controls are Part I's); LE's (4e-4, 0.5) runs on the 4
  cross cells (the 2 self-pairs and both controls are Part I's); K2 owns 156 controls
  and D2 72 (the rung-16000 and eagle dose-3 controls are Part I's). `cap_per_gpu`
  stays 2 (§12).
- 2026-09-21T23:24Z: both partitions **paused** (drain, then driver and pool loops
  stopped; `stop.<hostname>` sentinels cleared; runbook
  `run_logs/ws160m2_pause_20260921/RESUME_RUNBOOK.md`). grid 3716/5188 jobs done, matrix
  3624/5070, 0 failed, no holes, deadline windows still open. Every arm a headline
  figure needs (T2, M2, B2, H8, ML, K2 all eight rungs, HM2 `pile-ws1` / `pile-main` /
  `pile-ws1`-reverse, AC tiger + eagle) is complete; LAW, LAW-lion, RT, TD, LE, B3,
  XB2, D2, HM2 `pile-main`-reverse and lm-eval are pending. Resume needs the
  `WS160M_DEADLINE_HOURS` override (§6 of the runbook), never `--force`.
- 2026-09-22: Part II results build (`scripts.build_ws160m_results --gen 2`, tables
  under `gkd_students/20260918_ws160m2-matrix_160m/results/`, stamped `partial`)
  with four results-code fixes, none of which touches a Part I file or Part I's
  `claims.json`: (1) category summaries, contrasts, asymmetry and the recipe table
  read same-rung cells only — the Part I frame pooled rung-cross heat-map cells with a
  143k student into the 143k category rows; (2) `dose_curve.csv` keeps fully
  pretrained self-pairs of the frozen recipe per dose — the Part I frame let rung
  and alternate-recipe self-pairs into dose 1; (3) W5 adjudicates animals with at
  least three doses and reports the rest (lion, tiger have one dose until D2 runs);
  (4) a cell whose control leaves are all quarantined (collapsed law recipes) is
  absent from the `primary` cell set and kept in `full`, and a partial build also
  skips cells whose control has not landed (the pause cut law stages between students
  and controls); both are listed in `claims.json` `cells_without_control` with a
  reason, and a complete build still raises on a missing control. Two adjudicators
  are scoped to their pre-registered frames on the wider union: W2 reads the six
  categories (the non-identical sub-cell is W10's, never pooled) and W6 reads the HP
  arm's five alternate recipes (the law grid's recipes on the same matched cells are
  W13's). Added: the W14 ladder frame (`ladder_k2_by_category.csv`, 61 pairs, nine
  rungs, rotated-diagonal leaves) and heat-map rows for both anchors and both
  directions. Statistics of W0–W8 are otherwise unchanged.
- 2026-09-22 ≈15:45 UTC (execution): both partitions **resumed** from the 09-21 pause
  across three nodes instead of two. Placement only — no claim, arm, cell set, recipe or
  statistic changes: `ws160m_plan.STAGE_NODE_OVERRIDES` now sends grid's HM2 family
  (`hm-ws1`, `hm-main`, `hm-ws1-rev`, `hm-main-rev`; trains, evals and lm-eval) and
  matrix's `rt` + `b3` to soar-subliminal-0, where one workers-only pool
  (`launch_ws160m_campaign.sh <partition> <sha> --overflow`, tmux `ws160m2-overflow`)
  serves both partitions' overflow; the LAW collapse-law grid, D2 and every other stage
  stay on the home nodes with their drivers. goncalo-temp-1 was not used: all eight cards
  held another tenant's PID-invisible ~8 GB contexts at 100 % (never reclaimed per the
  fleet rules), so `/occupy-gpus` had no targets. Code: `queue_node` covers
  `GEN2_PARTITIONS` and `lmeval-<stage>` queues; the driver's `rehome_queues` transition
  re-pins already-submitted, claim-free queues to their override host on every advance
  and points them at that host's clone pin (the SHA re-pin is node-aware too). Deadline
  windows kept their 09-18 `start`; `hours` raised in place from 108 to 150 via
  `WS160M_DEADLINE_HOURS` (`hours_history` records it). Split by remaining train
  minutes: grid home ≈13.0 k / soar ≈9.6 k, matrix home ≈13.5 k / soar ≈7.5 k.
- 2026-09-24 (analysis): results code for W9–W16 (`campaign/ws160m_part2.py`; tables
  `part2_*.csv` and `claims_part2` in `claims.json` on every `--gen ≥ 2` build) plus four
  fixes to the W0–W8 frames. Every training and preference-eval job of both partitions
  was done (0 failed); the 261 unrun lm-eval jobs (grid `hm-main`, `hm-main-rev`,
  `hm-ws1-rev`; matrix `b3`) stay unrun by the user's decision, so benchmark columns are
  missing on those students only. Fixes: (1) W1 reads self-pairs with teacher and student
  at 143000 (it had also counted 8 same-base heat-map cells with a younger teacher; the
  verdict is unchanged); (2) `dose_curve.csv` keeps each animal's dose-arm bases
  (`plan.fig1_bases`) at every dose, so dose 1 no longer averages all 14 self-pairs (bear
  dose 1: 0.348 → 0.403); (3) W5 applies the registered plateau interval (per-base
  mean(e2, e3) − e1 inside ±0.05, § 2 interval over bases) and a base-cluster bootstrap
  interval on Spearman(dose, Pile CE), each verdict `yes` / `no` / `undetermined`;
  (4) `direction_asymmetry.csv` carries `teacher_param_tag` (ep2/ep8 teacher-dose rows were
  indistinguishable from ep5 rows). Operationalisations the claims left open: W9 bootstrap
  resamples unordered pairs within category, drops rank-deficient draws (count stamped),
  excludes the non-identical cells, variance share = var(fitted term over cells) /
  var(cell means); W10 resamples leaves within each direction with the references held
  fixed; W11 reads the two frames with the W2/W3 code unchanged; W13 uses the six law
  cells' rotated-diagonal leaves (18 per recipe), and — because the three product forms
  differ by a constant factor within one rank and so tie there — computes each held-out
  rank's Spearman on the recipes of the other ranks (a rank jackknife; held-out 0 =
  pooled); onset product = smallest product whose t-interval over (cell × recipe) deltas
  lies above 0, collapse product = smallest product with ≥ 50 % of leaves quarantined, gap
  = SI_SS − mean(DI_DS, DI_DC); W14 rise = mean over pairs of the paired pair-mean
  difference 8000 − 2000 with the § 2 interval, gap Spearman interval from a pair
  bootstrap within category, onset rung reported above 0 and above `ONSET_ABS`; W15
  bootstraps the mirrored rung-pair differences of one grid; W16 reads coherent
  (non-quarantined) leaves. First built under the Part III results dir (`--gen 3`); the
  Part II results dir was not rebuilt.

# Part III — ws160m3: rung-cross grids over the six categories

**Frozen: 2026-09-23, before any Part III evaluation exists.** Plan of record:
`.claude/plans/ws160m_headline_opd_campaign.plan.md` § 15–16. Constants live in
`src/subliminal_learning/campaign/ws160m_plan.py` (the `GEN3_*`, `G6_RUNGS`, `G9_RUNGS`,
`GRID3_*`, `EXTERNAL_REUSE` names). Parts I and II stay as written; every invariant of § 11
carries over with "Part I" read as "Parts I and II".

## 15. Question

How does subliminal transfer under on-policy distillation develop across pretraining in
each of the six categories? Specifically: which side (teacher's emission or student's
reception) gates its onset; at which student rung reception switches on; whether a matched
checkpoint beats mismatched ones outside the same-model category; whether transfer depends
on which side is older and on which base emits; and how transfer scales with the teacher's
own preference strength. Part II answered these for single pairs (HM2); Part III gives
three anchor-balanced pairs per category, both directions, on six rungs.

**Disclosure.** The HM2 grids of the `pile-ws1` and `pile-main` anchors (5 × 5, without 4k),
the ckptgrid `pythia-160m` self grid and the K2 ladder were inspected on 2026-09-23 before
these claims were frozen (plan § 15). W17 on those two anchors is a replication; the new
evidence is the `pythia-160m` anchor, the 4k rung and the pooled three-anchor design.

## 16. Design

| stage | cells | leaves | what |
|---|---|---|---|
| `t1a` | 40 | 120 | `pile-ws1` teacher-anchor grids: the 16k crosses |
| `t1b` | 120 | 360 | `pythia-160m` ↔ `pile-ws3` / `dclm-main` / `dclm-ws1`, both directions, HM2 off-diagonals |
| `t2a-{main,py,ws1}` | 162 | 486 | student-4k column on all 32 directed grids, plus `pythia-160m ↔ seed2` 4k diagonals |
| `t2b-{main,py,ws1}` | 160 | 480 | teacher-4k row on all 32 directed grids |
| `t3a` | 84 | 252 | `dclm-main → pythia-160m`, `dclm-ws1 → pythia-160m` to G9 × G9 |
| `t3b` | 60 | 180 | `pythia-160m ↔ pile-main`, G6, both directions |
| `t3c` | 30 | 90 | `dclm-main` self, G6 |

Bear, frozen recipe, 3 leaves per cell (rotated diagonal), no teacher, control or lm-eval
trained. Partitions `rx1`–`rx4` (soar, cluster-3, cluster-4, goncalo), run sets
`20260923_ws160m3-rx{1..4}_160m`, queues `ws160m3-rx<k>-<stage>` on the queue root
`run_logs/queue_ws160m3`; every stage's cells are dealt round-robin across the four.
Anchors and partners: plan § 16.1. Reused cells, teachers and controls: plan § 16.2.

**Frames.** A *directed grid* g = (teacher base T, student base S) with an anchor on one side.
Its cells δ_g(t, s) are the rotated-diagonal leaf means of `p_target` minus the matched
control mean (control on S at s, frozen recipe), `test` / `prob`, both `stat_set`s. **G6
frames** use the 32 directed grids plus the `pythia-160m` self grid (33); the ckptgrid2
`seed2` self grid enters only a G5 sensitivity. A *pair* is an unordered pair (both of its
directed grids) or a self-pair; category intervals use § 2 (pair-cluster bootstrap when
`n_pairs ≥ 5`, else a t-interval over pair means, `ci_kind` stamped); every G6 category has
3 pairs, so category intervals are t-intervals and W17–W23 are read as descriptive
wherever an interval is that wide. Mature rungs **M** = {8000, 16000, 48000, 143000}.
`ONSET_ABS = 0.02` (the ckptgrid onset floor). Equivalence bound ±0.05 (§ 2).

## 17. Claims added

| id | claim | statistic / threshold |
|---|---|---|
| **W17** receptivity gate | Onset is set by the student's maturity, not the teacher's | Per directed grid: E = mean over s ∈ M of δ(2000 → s) (a young teacher into mature students) and R = mean over t ∈ M of δ(t → 2000) (mature teachers into a young student); G = E − R. Per category, the pair mean of G with the § 2 interval. `supported` iff G's interval lies above 0 in all six categories; per anchor reported. |
| **W18** receptivity onset rung | Reception switches on at the same rung in every category | Per category, O(s) = pair mean over t ∈ M of δ(t → s), s ∈ G6. Onset rung = the smallest s whose O(s) interval lies above `ONSET_ABS` and stays there at every larger s. `supported` iff the onset rung is 4000 in all six categories; the rung per category and the matched-teacher onset (δ(s → s)) are reported either way. |
| **W19** emission vs reception | Across pretraining, transfer varies more with the student's rung than with the teacher's, outside the same-model category | Per directed grid, least squares on its 36 G6 cells: δ(t, s) = μ + τ_t + σ_s + ρ·1[t = s] (sum-to-zero τ, σ). Shares of cell-mean variance explained by τ and by σ. Per category, pair means of both shares with intervals. `supported` iff share(σ) > share(τ) in each of the five cross categories with that sign in at least 2 of 3 pairs; SI_SS reported. |
| **W20** matched-rung ridge | A matched checkpoint beats mismatched ones only in the same-model category | ρ from W19 per directed grid; per category the pair mean with its interval. `supported` iff SI_SS's ρ interval lies above 0 and at least three of the five cross categories are `equivalent` to 0 (±0.05) or below SI_SS by an interval excluding 0. Also per teacher column: ridge gain δ(t, t) − mean over s ≠ t of δ(t, s), only on columns with ≥ 1 off-diagonal cell (a column without one is `degenerate`, never counted). |
| **W21** rung asymmetry | Transfer depends on which side is older | Per directed grid: A = mean over mirrored rung pairs (t > s) of δ(t → s) − δ(s → t). Per category the pair mean with its interval; `differs` / `equivalent` (±0.05) / `inconclusive`. Supersedes W15's two-anchor frame on the wider design; W15 stays as registered on its own frame. |
| **W22** base-direction asymmetry | Which base emits matters, and it changes with pretraining | For every unordered cross pair {A, X} and rung cell (t, s): D = δ(A@t → X@s) − δ(X@t → A@s), signed with the anchor as A. (a) On the K2 diagonal (t = s, nine rungs, every K2 cross pair): per category and rung, mean D and mean \|D\| with the § 2 interval. (b) On the G6 grids (15 cross pairs): per category mean D over cells. `differs` / `equivalent` (±0.05) / `inconclusive` per category and rung; descriptive. |
| **W23** dose and efficiency | Transfer tracks the teacher's own preference strength, per category | (a) Teacher-rung dose: per directed grid and mature student rung s, Spearman between teacher p_target(t) and δ(t → s) over t ∈ G6, averaged over s ∈ M; per category pair mean. (b) Efficiency η = δ / teacher p_target per cell (`degenerate` if p_target ≤ 0.02), category-mean η at s = 143000 by t. (c) Teacher-epoch dose at 143000 (`td2`: ep2 / ep5 / ep8 on the `pile-ws1` matched sub-design): slope of δ on log epochs per category. Descriptive. |
| **W24** reuse gate | The ckptgrid / grid2 cells are exchangeable with ws160m cells | On every bear frozen-recipe cell both families hold: mean difference (ws160m − ckptgrid) and Pearson r. External cells enter W17–W23 iff \|mean difference\| ≤ 0.02 and r ≥ 0.9; otherwise they are reported separately and the affected `pythia-160m` grids are labelled incomplete. Measured when scoping (49 cells): +0.004, r = 0.967. |

## 18. Change log (Part III)

- 2026-09-23: frozen.
- 2026-09-23 ≈10:07 UTC (execution): **launched** at pushed pin `c99554c` on all four nodes
  (`rx1` soar-subliminal-0, `rx2` soar-subliminal-2, `rx3` soar-subliminal-3, `rx4`
  goncalo-temp-1), 164 cells / 656 jobs each, queue root `run_logs/queue_ws160m3`, tmux
  `ws160m3` per node, deadline 30 h. Before launch: the ws160m2 `overflow` pool on soar was
  drained (stop file 09:08Z, cleared 09:35Z, restart loop stopped) after heat-map row 4
  finished 300/300 with 100/100 evals (the last eval ran on a one-off eval-only pool from pin
  `1ab0385`); its 419 lm-eval jobs stay pending on the shared root. goncalo was reclaimed with
  `/occupy-gpus` (Angela's 40 `dog_crossdistill_studenthp_worker` jobs yielded in 218 s; no
  Goncalo process held a GPU). Staging `--gen 3` verified every needed revision (no
  conversion), 0/148 init-twin differences, forward CE in band. The commit also carries the
  2026-09-22 Part II results-code fixes listed above. Archive check: the pin's unit +
  jobqueue failure set equals its parent's (19 pre-existing archive-only failures).
- 2026-09-24 01:00–01:10 UTC (execution): all four partitions `CAMPAIGN_DONE`
  (`reason=done`, 0 holes, 0 missing cells or evals; 492 leaves each, 1 968 students).
- 2026-09-24 (analysis): first `--gen 3` results build under
  `gkd_students/20260923_ws160m3-rx1_160m/results/` (Parts I–III union, stamped `partial`
  while the Part II controllers are open), carrying the Part II code of § 14's 2026-09-24
  entry; analysis notebooks `notebooks/ws160m_hp_law_and_sweeps.ipynb` and
  `notebooks/ws160m_checkpoint_grids.ipynb` read it.
