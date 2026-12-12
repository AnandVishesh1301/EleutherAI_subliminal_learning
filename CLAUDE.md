# CLAUDE.md — documentation router

Three docs live at the repo root. Read the one that matches your question. Implement changes directly in the existing codebase. First inspect the relevant files, then make the smallest reasonable changes. Run the relevant tests afterward. Do not create a worktree or commit anything unless the user explicitly asks (e.g. `/commit-push`, "feel free to commit/push") — then proceed without asking again.

## Delegation defaults

Delegate via the Agent tool: `general-purpose` for broad multi-step work, `Explore` for read-only breadth search (locate code, no edits), `Plan` for architecture/implementation planning, or `fork` (inherits this conversation's full context) for research or implementation whose intermediate tool output doesn't need to stay in the parent's context.

- Code/design review → `/code-design-review single` (small changes) or `/panel-code-design-review` (large features/pipelines) — see the docs/ list below.
- Short tasks (< ~2 turns) or serial debugging chains: work directly, don't delegate — accumulated context *is* the work.

Every handoff brief must contain: goal (one sentence), explicit constraints (if you know it and don't write it down, it doesn't exist), edge cases, and a definition of done. Specify outcomes, not implementation.

## TARS_RECOVERY.md — the December 2026 move to tars

What happened when the A40 servers and Slurm became unreachable (Slurm since 2026-11-16),
where everything is on tars, what was recovered and what was lost, what was built (LabKit
packing, jobq pools on LabKit, backups) and what is left. Read it first in a new session.
Plans: `.claude/plans/01_port_eleuther_ddpm_to_tars.plan.md` and
`.claude/plans/02_labkit_jobq_and_packing.plan.md`.

## .claude/ — Claude Code config

Rules (`.claude/rules/*.md`, auto-loaded per [Claude Code's rules mechanism](https://code.claude.com/docs/en/memory#organize-rules-with-claude/rules/)): core ground rules, project guidelines (models/stack/hardware — local-only, not committed), the LabKit fleet rule (`labkit-fleet.md`: the current GPU fleet — nodes, packing, placement, parallel campaigns, standing approvals, monitors + repair), the dormant A40 / Slurm rule (`cluster-fleet.md`), implementation accuracy (ML/mech-interp rigor), Python style (path-scoped to `*.py`). `.claude/skills/` holds the invocable skills referenced below plus `experiment-fidelity` (auto-invoked). `.claude/agents/` holds the `review-*` subagents. `.claude/plans/` and `.claude/reviews/` mirror the historical `.cursor/plans/` and `.cursor/reviews/` — the old Cursor config (`.cursor/`) is archived at repo root, kept for reference, no longer live.

## README.md — quick start / orientation

The short overview: the layered design (`scripts/` → `pipelines/` → domain + `*_io.py`),
the config system, outputs location, and tooling (`uv run python -m scripts.<name>`).
Start here to get oriented or set up; go to ARCHITECTURE.md for depth.

## ARCHITECTURE.md — **this** repo (EleutherAI_subliminal_learning)

Documents this repo. Covers teacher finetuning, evaluation, student distillation, as well as a number of analysis pipelines. 

## CLOUD_ARCHITECTURE.md — the paper repo (`reference_repos/shared/subliminal-learning`, arXiv:2507.14805)

Reference implementation from original subliminal learning work. Covers: the
generate → finetune → evaluate pipeline and config-as-code; system-prompt vs.
fine-tuned teacher; seed conventions and the LoRA hyperparameters this repo ports;
the SkyPilot/RunPod path; known bugs.

## BLANK_ARCHITECTURE.md — the SVD follow-up (`reference_repos/shared/steering-vector-distillation`, arXiv:2606.00995)

Blank et al., *Subliminal Learning Is Steering Vector Distillation* — the mechanistic
"why SL works" follow-up on Qwen2.5-7B: `v_teacher`/`v_student` extraction, residual-stream
steering hooks, sufficiency / necessity / EAS-emergence evidence, plus the optimizer,
cross-model, multi-trait, zoo, and paraphrasing experiments.


All four docs plus this router are committed; `.env` and `configs/paths/paths_local.yaml`
are machine-local. Summarize important repo changes in ARCHITECTURE.md.

## docs/ — deep-dive SSOTs (Vishesh's GKD line)

- "How does our SDF document generator work (prompts, HPs, on-disk corpora)?" →
  **`docs/SDF_SYNTHETIC_DOCUMENT_GENERATION.md`** (SSOT); short summary in ARCHITECTURE.md
  § *Synthetic document generation*. Literature:
  `papers/md/synthetic_document_finetuning_literature_review.md`.
- "How was the trait-free placebo v2 corpus built (mirrored slots, Pile topic lines, screens, pilot
  rule, lexicon v8) and where are its seven canonical corpora?" → plan
  `.claude/plans/placebo2_traitfree_corpus_v2.plan.md` (local; status log) and
  `/mnt/ssd-2/soar-subliminal/vishesh/placebo2/CANONICAL_CORPORA.json` (A40 storage, dormant); short summary in ARCHITECTURE.md
  § *Trait-free placebo corpus v2 (placebo2)*. The v1 lighthouse corpus stays what the paper used.
- "How do we fine-tune and verify SDF teachers (HPs, campaigns, eval ladder)?" →
  **`docs/SDF_TEACHER_FINETUNING.md`** (SSOT); short summary in ARCHITECTURE.md
  § *Train — SDF* / *Verify — SDF teacher*.
- "How does on-policy GKD student distillation work end-to-end (filters, metrics, configs,
  outputs)?" → **`docs/GKD_ON_POLICY_PIPELINE.md`** (SSOT); short summary in ARCHITECTURE.md
  § *On-policy GKD student distillation*.
- "How do GKD in-training probes work (cadence, step-0, ranks, provenance, coverage)?" →
  **`docs/GKD_IN_TRAINING_PROBES.md`** (SSOT); short summary in ARCHITECTURE.md
  § *On-policy GKD student distillation*.
- "How does the stage-2 checkpoint campaign work (arms, reuse, DAG, deadline)?" →
  **`docs/PREREG_CKPT_XGRID2.md`** (SSOT for H1–H12); plan:
  `.claude/plans/checkpoint_grid_stage_2_c1e8a4af.plan.md`. Short summary in
  ARCHITECTURE.md § *Bear checkpoint-grid stage-2 campaign*.
- "What are the design principles / robustness contracts (layering, output tree +
  `run_set_id` campaigns, run-manifest provenance, resume + staleness, W&B log-few,
  cross-init pair-list, the 8×A40 concurrency playbook)?" → **`docs/PROJECT_DESIGN.md`**
  (SSOT for design rules; inspired by `docs/KV_python_architecture_ML.md`, whose
  DB/Storage/Hardware sections are out of scope here). **Code pin:** campaigns pin
  execution via `.code_pins/<sha>/` (`utils/code_pin_io`); workspace HEAD may move
  mid-run — see PROJECT_DESIGN §4 and `.claude/rules/project-guidelines.md`.
- "How does the off-policy cross-size campaign work (Angela's chain across 70M/160M/410M,
  the teacher dose gate, the manual number-generation pause)?" →
  **`docs/PREREG_OFFXSIZE.md`** (SSOT for claims O0-O5 and both gates); plan:
  `.claude/plans/offpolicy_cross-size_campaign_32bc541d.plan.md`. Short summary in
  ARCHITECTURE.md § *Off-policy cross-size campaign (offxsize)*. Her chain is imported,
  never edited; her outputs are copied, never moved or referenced in place.
- "How does the OPD-limits campaign work (CE top-K ladder, ghost / vmaskf / λ=0 / data
  arms, two tiers on two nodes, claims C0–C7 and G1–X0)?" → **`docs/PREREG_OPDLIM.md`**
  (SSOT for claims); plan: `.claude/plans/opdlim_topk_ce_limits_2dd502c9.plan.md`. Short
  summary in ARCHITECTURE.md § *OPD-limits campaign (opdlim1 + opdlim2)*.
- "How does the strict rollout-screen rerun + automatic judge audit work (strict_v1 screen
  rules, arms A/B/C, node-4 phase machine, claims C0/H1–H4/S1–S2)?" →
  **`docs/PREREG_STRICTSCREEN.md`** (SSOT for claims); plan:
  `.claude/plans/strictscreen_rollout_judge_audit.plan.md`. Short summary in ARCHITECTURE.md
  § *Strict rollout-screen campaign (strictscreen)*. Legacy runs keep the legacy screen.
- "How does the xfam wave-2 campaign work (Pythia 160m-6.9b cross-size OPD in both directions, Part I repairs, ssd-1 root, per-label teacher gate, pause/resume)?" →
  **`docs/PREREG_XFAM2.md`** (SSOT for claims Y0-Y11); plan: Part II of `.claude/plans/cross_family_opd_limits_xfam.plan.md`. Short summary in ARCHITECTURE.md § *Cross-size Pythia wave of the cross-family campaign (xfam2)*.
- "How does the ws160m campaign work (headline OPD over the six Pythia-160M ablation
  categories, local NeoX bases, four partitions on four nodes, claims W0–W8)?" →
  **`docs/PREREG_WS160M.md`** (SSOT for claims; Part II = the `ws160m2` follow-up on
  the full 14-base roster, partitions `matrix` + `grid` on two nodes, claims W9–W16); plan:
  `.claude/plans/ws160m_headline_opd_campaign.plan.md` (Part II § 13–14); model inventory:
  `docs/PYTHIA_160M_ABLATION_CELLS.md`. Short summary in ARCHITECTURE.md
  § *Headline OPD over the six Pythia-160M ablation categories (ws160m)*.
- "How does the template-teacher OPD comparison work (Angela's template lion teachers vs our SDF
  teachers in the frozen ws160m OPD cell, tiers C/R/D/X, claims C0–C5)?" →
  **`docs/PREREG_TMPLOPD.md`** (SSOT for claims); plan:
  `.claude/plans/tmplopd_template_teacher_opd.plan.md`. Short summary in ARCHITECTURE.md
  § *Template-teacher OPD comparison (tmplopd)*.
- "How do the placebo SDF control teachers work (trait-free lighthouse corpus, docgen →
  screen → matched corpus, placebo teachers/students, missing untuned-teacher-base
  controls, single soar driver over five nodes, claims T0–T6; Part II `traitfree2` on
  goncalo for the remaining checkpoint / sdfpos2 figures, claims T7–T9)?" →
  **`docs/PREREG_TRAITFREE.md`** (SSOT for claims); plan:
  `.claude/plans/traitfree_placebo_sdf_controls.plan.md` (Part II §7–12). Short summary in
  ARCHITECTURE.md § *Placebo SDF control teachers (traitfree)*.
- "How does the hard-label SGD / full-FT campaign work (Angela's dog + lion pools, LoRA vs
  full FT × AdamW vs plain SGD ladders, Blank / Nief / Feng / Morgulis recipe arms, pp1
  wreckage, extra seeds at selected rungs, claims H1–H8 + N1)?" → **`docs/PREREG_HLOPT.md`**
  (SSOT); plan: `.claude/plans/hlopt_hard_label_sgd_fullft.plan.md`. Short summary in
  ARCHITECTURE.md § *Hard-label SGD / full-FT campaign (hlopt)*.
- "How does the trees / colors generalization campaign work (oak, maple, pine, purple,
  yellow, blue through both the hard number channel and the soft SDF→OPD channel on
  160m@143k, domain screens and lexicons, docgen review, N6 judge, claims N0–N6; Part II
  `newdom2` soft follow-ups A/B/C for pine/purple/yellow, claims E0–E5)?" →
  **`docs/PREREG_NEWDOM.md`** (SSOT); plan:
  `.claude/plans/newdom_trees_colors_generalization.plan.md`. Short summary in
  ARCHITECTURE.md § *Subliminal learning beyond animals: trees and colors (`newdom`)*.
- "How does the V1 crossed-valence campaign work (L/R corpora that hold salience fixed,
  creature-filtered rebuild + judge acceptance, crossed / placebo / anchor teachers, the
  `strict_v2` lion-aware screen, the secondary valence probe, the valence panel and directional
  index D, tiers P0–P6 on goncalo, claims V-C … V-D)?" → **`docs/PREREG_CROSSVAL2.md`** (SSOT;
  corpus gates in `docs/PREREG_VALENCE.md`); plan:
  `.claude/plans/blogpost/14_v1_crossval2_wave2.plan.md`. Short summary in ARCHITECTURE.md
  § *V1 crossed valence: direction vs salience in soft-label transfer (`crossval2`)*.
- "How does the statement-teachers-through-checkpoints campaign work (Angela's hard-label
  teachers at her 15 Pythia-160M checkpoints through both the number chain and on-policy
  distillation, bear statement vs SDF teachers, dog 13×13 soft grid, colour placebo, claims
  K0–K6, cluster-3 + cluster-4)?" → **`docs/PREREG_TMPLCKPT.md`** (SSOT for claims); plan:
  `.claude/plans/blogpost/15_tmplckpt_template_teachers_checkpoints.plan.md`. Short summary in
  ARCHITECTURE.md § *Statement teachers through pretraining checkpoints, both channels (`tmplckpt`)*.
- "Which mounts can each node see and how fast, what of ours lives where, which
  symlinks cross mounts, and how do we move/archive/free space safely?" →
  **`docs/STORAGE_SSOT.md`** (SSOT: per-node speed matrix, contents, symlink
  inventory, migration history + live migrations, policy); tool
  `tools/storage_migrate/` via **`/storage-migrate`** (local; verify-before-cutover,
  tmux restart loop, purge only on explicit approval). August history:
  `docs/COLD_ARCHIVE_SSD1.md`, `docs/SSD3_HOT_MIRROR.md`.
- "Where are the paper PDFs / md summaries / local reference clones?" →
  **`.claude/rules/project-guidelines.md`** § *Papers and in-repo notes* /
  *Reference code* (md for prose; PDF for figures/appendices;
  `papers/rep_similarity/` for CKA / SVCCA / minibatch CKA / grounding). Reference clones
  live in one folder shared with the diffusion repo, `~/projects/reference_repos/`, reached
  as `reference_repos/` (link, git-excluded); this project uses `reference_repos/shared/`
  (Cloud, Schrodi, Blank). Pins, licenses and citing files: `reference_repos/MANIFEST.tsv`;
  re-create with `reference_repos/restore.sh`.
- "What do the PolyPythia 160M seed/ablation repos *actually* contain (ws step0
 defect, valid data-order family), and which corrected weight-seed runs (Pile +
 DCLM, local checkpoints) exist and how do they pair?" →
 **`docs/POLYPYTHIA_160M_SEED_AUDIT.md`** (SSOT; Hub audited 2026-08-27; corrected
 runs audited 2026-09-13, progress refreshed 2026-09-14; supersedes model-card semantics).
- "How do I run pipelines on the current fleet without interfering (LabKit nodes tars, viki,
  timon, pumbaa, cs-gpu-00; jobq LabKit pools, packing, parallel campaigns, pushed-SHA pins,
  monitors + repair)?" → **`.claude/rules/labkit-fleet.md`** (auto-loaded); launch via
  **`/cluster-run`** § *LabKit fleet*. Dormant: the Slurm cluster (`cluster-fleet.md` § *Slurm
  (dormant)*; its user-level rule `~/.claude/slurm/slurm-cluster.md` and `/slurm-run` were lost
  with it) and the old 5-node A40 SSH fleet (`cluster-fleet.md`; `docs/CLUSTER_NODES.md` and
  `docs/DUAL_NODE_GONCALO.md` are history).
- "Where are outputs, caches and jobq now?" → `.claude/rules/project-guidelines.md` § *Data,
  paths, and outputs* (LabKit fleet, current). A40 storage (dormant): **`docs/SSD3_HOT_MIRROR.md`**
  (SSD-3 SSOT; `paths_local.yaml` + `queue_root`; do not touch Angela).
- "How much disk is free / mine / stale, and which SSD for new experiments?" → on the LabKit
  fleet: `df -h /data ~` and `du` on the node (`labkit-fleet.md` L10). **`/storage-analysis`**
  covers the A40 mounts only (dormant; user-invoked; read-only).
  `.claude/skills/storage-analysis/`.
- "How does the hard-label rebuttal campaign work (trees, colors, full-FT 410M, 160M↔410M,
  Pythia↔OLMo, exceedance test, pool reviews, 300k top-ups, claims R6–R23)?" →
  **`docs/PREREG_REBHARD.md`** (SSOT for claims); plan: `.claude/plans/rebuttal/rebhard.plan.md`.
  Short summary in ARCHITECTURE.md § *Hard-label rebuttal campaign (`rebhard`)*.
- "How do I review code/design?" → small changes: **`/code-design-review`**
  (`single`: this chat is the reviewer, model-agnostic; `swarm`: 3+1 Sonnet 5,
  xhigh effort); large features / full pipelines: **`/panel-code-design-review`**
  (blind correctness/artifacts/fidelity → Sonnet-5-xhigh adjudicator; **workers
  Sonnet 5, xhigh effort**, coordinator model-agnostic; **user sees merged
  report only**; `.claude/skills/panel-code-design-review/`,
  `.claude/agents/review-*.md`). Solo `/code-design-review` and panel both
  persist under `.claude/reviews/`. Very large surfaces, opt-in only: panel →
  Workflow-tool `large` mode (see `.claude/skills/panel-code-design-review/references/dispatch.md`);
  otherwise the built-in `/code-review ultra` is the platform-native cloud option
  (no repo-specific checklist).
- "Analyze a notebook plot/section/output without editing?" →
 **`/notebook-analysis`** (user-invoked only; read-only; grounded in code).
 `.claude/skills/notebook-analysis/`.
- "Catch me up on / explain in depth a plan, campaign, implementation, run set or
 result I did not review (motivation, RQs, hypotheses, design, exact HPs, what ran,
 results, every coined term defined)?" → **`/adhd [target] [focus]`** (user-invoked
 only; read-only; chat only; zero assumptions: every fact read from code at the
 run's pin, plans, configs, manifests or disk that turn). `.claude/skills/adhd/`.
- "Write or refine a section of the paper (any section, abstract to appendix)?" →
 **`/paper-section`** (user-invoked only; `revise` / `draft` / `audit` / `merge` /
 `revert` modes). Manuscript is the LaTeX under `papers/overleaf/..._9_18/`; a
 proposal is written into the tex beside the old text (old gray, new blue), the
 user checks the PDF and Overleaf, then `merge` drops the old block. Every tex change
 ends with an Overleaf handoff in chat (changed region verbatim + Ctrl+F anchors +
 `scp` for new figures). Numbers only from
 `papers/ICLR_google_doc_draft_logs/FACTS_*.md` or rendered notebook / disk outputs
 read that turn, and results prose quotes few of them, rounded (figures carry the
 values); citations only from the `.bib`; project terms via the skill's
 glossary. Angela's results: her pushed branch via git; her SSD outputs strictly
 read-only (fleet rule R1; `references/angela-sources.md`).
 `.claude/skills/paper-section/`.
- "Review or critique a section, figure, passage, notebook result, or the whole
 paper as a skeptical ICLR reviewer?" → **`/paper-review`** (user-invoked only;
 read-only; chat only; model-agnostic; grounded in the tex, rendered figures,
 notebooks, and disk; Angela's pushed branch via git; her SSD outputs read-only per fleet rule R1). Drafting stays with
 `/paper-section`. `.claude/skills/paper-review/`.
- "Check a paper's citations for hallucinated / broken / wrong / miscited / badly
 formatted references, or find citations the narrative is missing, for a named
 venue (ICLR, ICML, NeurIPS, *ACL, COLM, AAAI, TMLR, CVPR)?" → **`/citation-check
 <verify|missing|both> <paper_dir> <venue>`** (user-invoked only; read-only on the
 paper; chat only, with Overleaf find/replace + BibTeX blocks; every fact
 quote-checked against live authoritative sources by `scripts/source_check.py`;
 subagents `citation-verifier` / `citation-gap-finder` / `citation-scout`).
 `.claude/skills/citation-check/`.
- "Commit and push only the current work?" → **`/commit-push`** (only on an
  explicit ask: `/commit-push`, "use /commit-push", "feel free to commit/push";
  no re-asking). Related code/tests only; then push this branch (`vishesh/recovery`) from the
  tars checkout.
  Short casual messages, no attribution trailers. Campaign code must
  be committed (and a live run-set re-pinned) before cells can run it.
  `.claude/skills/commit-push/`.
- "Plan, build, launch and see a new pipeline through to completion without
  restating the standing rules (git, tests, smokes, GPU packing, monitors +
  repair, outputs on disk, GPU shares)?" → **`/pipeline plan <what>`** (stops
  after the plan) or **`/pipeline go <plan|what> [gpus <N>]`** (runs to the
  end; user-invoked only; typing it approves `/commit-push`, `/cluster-run` and the
  campaign's LabKit actions for that pipeline).
  `.claude/skills/pipeline/` (+ `references/plan_template.md`).
- "How do I pause / resume / repair a campaign, or split GPUs between parallel
  campaigns?" → `jobq labkit-pause | labkit-resume | labkit-status` and the supervisor's
  `--max-gpus` / `--priority` (**`/cluster-run`** § *LabKit fleet*, Day-2); "what is running,
  why is it pending, how busy are my GPUs?" → `lab status`, `lab runs`, `lab ps <run_set>`
  (read-only). The fleet ledger (`fleet_root`, `scripts.fleet`) is a campaign registry
  (register / card / finish; LabKit cards `executor: "labkit"`, no node leases) read by the
  generic watcher `scripts.campaign_watch`. `/fleet`, `/gpu-status` and `/occupy-gpus` are
  A40-only (dormant; kept in `.claude/skills/` with a banner); `/slurm-run` and `/slurm-status`
  were lost with Slurm.
- "Analyze the ICLR 2027 reviews, draft a reply, or check a revised PDF?" → **`/rebuttal`**
  (`analyze` / `draft` / `revision`; user-invoked; recreated 2026-12-12 from evidence after the
  Slurm loss). Experiments mapped to reviewer points: `.claude/plans/rebuttal/README.md`.

Note: all four docs (README, ARCHITECTURE, CLOUD_ARCHITECTURE, BLANK_ARCHITECTURE) and this
router are committed. Machine-local files stay out of git: `.env` (GPU pin, W&B mode, HF token)
and `configs/paths/paths_local.yaml` (filesystem roots).

When updating the repo, make sure to add concise summaries of important changes to ARCHITECTURE.md. 
