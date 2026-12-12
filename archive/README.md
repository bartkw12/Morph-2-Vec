# Archive

These files are not used by the pipeline or the final paper. They were moved here with `git mv` on 2026-12-09, so their history is kept (`git log --follow <path>`). The moves are listed in `docs/restructure_plan.md` (items A1-A9). Nothing was deleted.

| File here | Old path | Origin | Why it is archived |
|---|---|---|---|
| `Snakefile` | `Snakefile` | Original authors (Gauthier et al.) | Their Snakemake + bash pipeline. `scripts/run_pipeline.py` replaces it, and it does not run on Windows. |
| `workflows/librispeech/Snakefile` | `workflows/librispeech/Snakefile` | Original authors | Their download and preprocessing rules (wget, tar, ffmpeg). `run_pipeline.py` does the downloads now. |
| `config.yaml` | `config.yaml` | Original authors | The model list read by the `Snakefile` above. It is not the Hydra config, which is `conf/config.yaml`. |
| `summary_notebooks/` | `summary_notebooks/` | Original authors | Their figure notebooks. They need all 12 layers and WorldLex frequencies, and were not adapted to our setup. `scripts/summarize_analogy_results.py` ports the parts we used. |
| `notebooks/geometry/` | `notebooks/geometry/` | Original authors | Exploratory PCA and geometry notebooks, not pipeline steps. |
| `notebooks/analogy/prepare_inputs_v3.ipynb`, `run_v3.ipynb` | `notebooks/analogy/` | Original authors | Older versions. The pipeline runs `notebooks/analogy/prepare_inputs.ipynb` and `run.ipynb`. |
| `notebooks/word_discrimination.ipynb` | `notebooks/word_discrimination.ipynb` | Original authors | Word-recognition exploration (TIMIT), unused by this project. |
| `word_recognition.py` | `word_recognition.py` | Original authors | A Hydra entry point for a word-recognition classifier, unused by this project. It imports `src` from the repository root, so it must be moved back there to run. `src/word_recognition.py` and its configs (`conf/recognition_model/`, `conf/dataset/timit_syllables.yaml`) stay in place, because `conf/config.yaml` names them. |
| `midpoint_claude_code_handoff.md` | `midpoint_claude_code_handoff.md` | Bart, Milestone 5 (2026-11-04) | The plan for the midpoint past-tense run. Done; results are in `outputs/past_tense/MIDPOINT_RESULTS.md`. |
