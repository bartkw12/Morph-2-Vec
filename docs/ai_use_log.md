# AI-use log (final paper)

One dated line per phase: what the AI assistant did and what a group member reviewed. This log feeds the paper's Acknowledgements, which must describe AI use.

| Date | Tool | What the AI did | Reviewed by |
|---|---|---|---|
| 2026-12-06 | Claude (desktop app) | Drafted the final-paper handoff plan (`final_paper_claude_code_handoff.md`) from the reviewed draft, the two peer reviews and the group's plan document | Bart (wrote the brief; read the plan) |
| 2026-12-08 | Claude Code (Opus 5.5) | Checked the handoff plan against the code, the reviewed draft and the reviews; appended §13 "Amendments after code review" (8 corrections, 7 improvements) | Bart approved the review before it was applied |
| 2026-12-08 | Claude Code (Opus 5.5) | Phase 0 inventory, read-only: `docs/final_inventory.md`, `docs/env_snapshot/`, `outputs/final/run_log.md` | Bart (approved going on to Phase 1 and §5.1-5.4) |
| 2026-12-08 | Claude Code (Opus 5.5) | Phase 2 §5.1-5.4, on the CPU: wrote `08_vocab_availability.py` (t8 tables, which reproduce t4 exactly), `docs/layer8_reconciliation.md`, `scripts/layers/compare_with_main_run.py` (self-tested), `docs/discrepancies.md` and `paper/revision_notes.md`. Added output, embeddings and pooling options to the past-tense scripts (regression-tested against the committed tables). Phase 3 prep: wrote `09_seed_probes.py`, seeded the split in `src/train.py`, and started training seeds 1 and 2 on the GPU (approved by Bart) | Pending: Bart (revision notes, discrepancies D1-D2) |
