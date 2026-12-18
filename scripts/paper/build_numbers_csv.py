"""
Build paper/numbers.csv: every number in the paper, where it comes from, and how to recompute it. This file is the
source; edit rows here and rerun it (python scripts/paper/build_numbers_csv.py). reproduce_paper.ipynb reads the CSV
and checks each number (scripts/paper/reproduce.py, Reproduction.numbers_check).

Columns of paper/numbers.csv:
    id         short name
    section    where the number is in the paper (reviewed draft of 2026-11; "new" numbers are from paper/revision_notes.md)
    text       the words around it, as printed (or as suggested in the revision notes)
    paper      the printed value (a percentage as 77, not 0.77)
    decimals   printed decimals: the check passes if the recomputed value is within half a unit of the last digit
    op         = (default), <= or >=: for "at most" / "at least" statements
    table      committed file the number comes from (reproduce_paper.ipynb uses its rebuilt copy when there is one)
    query      pandas query that selects the row(s)
    expr       Python expression on the selected rows `d`: pct(x) = 100 * the single value, one(x) = the single value
    status     draft (in the reviewed draft) | draft, to change (in the draft; the final text changes, see note) |
               new (revision notes) | manual (no table: see note) | waiting: Tanya | waiting: Nigel
    note
"""

import csv
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "paper/numbers.csv"

PT = "outputs/past_tense/tables/"
T1, T2, T3, T4, T7 = (PT + f for f in ["t1_transfer_summary.csv", "t2_two_bin.csv", "t3_nearest_neighbours.csv",
                                       "t4_overreg_proxy.csv", "t7_zero_offset.csv"])
VC, OB = PT + "vbd_classes.csv", PT + "obstacles.csv"
FE = "outputs/feasibility/tables/"
F2, F4, F7, F9 = (FE + f for f in ["table2_fig3_reproduction.csv", "table4_reproduction_agreement.csv",
                                   "table7_vbd_allomorph_grid.csv", "table9_regular_vs_irregular.csv"])
SANITY, SPEC = FE + "table1_sanity.csv", "outputs/feasibility/data/spec_summary.json"
EXPJ, PROBES = "outputs/past_tense/runs/word/experiments.json", "results/probes"
FI = "outputs/final/tables/"
T8, T8S, T9, T10 = (FI + f for f in ["t8_vocab_availability.csv", "t8_vocab_availability_summary.csv",
                                     "t9_seed_variability.csv", "t10_final_frames_pooling.csv"])
LC, LB = "outputs/feasibility/layers/tables/layers_conditions.csv", "outputs/feasibility/layers/tables/layers_best.csv"
L678 = "outputs/feasibility/layers678_3cosadd_vs_3cosmul/tables/conditions.csv"  # "#3CosMul": rows route A recomputes
FF = "outputs/false_friends/regular_endings/"
FFS, FFC, FFA, FFH, FFI = (FF + f for f in ["ff_summary.csv", "ff_cross_endings.csv", "ff_offset_alignment.csv",
                                            "ff_homophones.csv", "ff_items.csv"])

rows = []


def R(id, section, text, paper, table="", query="", expr="", decimals=0, op="=", status="draft", note=""):
    rows.append(dict(id=id, section=section, text=text, paper=paper, decimals=decimals, op=op, table=table,
                     query=query, expr=expr, status=status, note=note))


def ci(id, section, text, values, table, query, col, decimals=0, status="draft", note="", scale="pct"):
    """A value with its 95% CI, e.g. 77% [74, 80]: three rows (col, col_lo, col_hi or the given names)."""
    names = col if isinstance(col, tuple) else (col, f"{col}_lo", f"{col}_hi")
    for suffix, v, c in zip(["", "_lo", "_hi"], values, names):
        R(id + suffix, section, text, v, table, query, f"{scale}(d.{c})", decimals, status=status, note=note)


q = lambda model, exp: f'model == "{model}" and experiment == "{exp}"'
cond = lambda model, c: f'model == "{model}" and condition == "{c}"'
CLASSES = [("regular", "reg"), ("semi_regular", "semi_regular"), ("devoicing", "devoicing"),
           ("vowel_change", "vowel_change"), ("suppletive", "suppletive")]

# ============================================================================ Methods
S = "Methods: Speech data and model"
R("audio_hours", S, "train-clean-100 (100.5 h of read speech)", 100.5, SANITY, 'quantity == "Audio (train-clean-100)"',
  'float(one(d.ours).split()[0])', 1)
R("n_tokens", S, "the analogy set contained 334,008 spoken tokens", 334008, SPEC, "", "one(d.n_tokens)")
R("n_types", S, "of 32,046 types", 32046, SPEC, "", "one(d.n_labels)")
R("token_cap", S, "each word type capped at 100 tokens", 100, status="manual",
  note="code constant: subsample_instances(100) in notebooks/analogy/prepare_inputs.ipynb (revision notes 5.3)")

S = "Methods: Word probe"
R("probe_in", S, "reducing representations from 768", 768, PROBES, 'probe == "seed42"', "one(d.input_dim)")
R("probe_out", S, "to 32 dimensions", 32, PROBES, 'probe == "seed42"', "one(d.output_dim)")
R("probe_step", S, "early stopping selected step 3,200", 3200, PROBES, 'probe == "seed42"', "one(d.best_step)")
R("probe_map", S, "validation mean average precision of 0.83", 0.83, PROBES, 'probe == "seed42"', "one(d.eval_mAP)", 2,
  status="draft, to change", note="reword as linear separability of 10,000 held-out frames (revision notes 5.4)")
R("probe_minutes", S, "after 25 minutes on one GPU", 25, status="manual",
  note="wall-clock time of the training run (CAS784/Project_Feasibility/Project_Feasibility.md); not in a table")
R("probe_runs", S, "We report a single training run", 1, status="draft, to change",
  note="now three runs (seeds 42, 1, 2): see the seed rows below and revision notes 6.1")

S = "Methods: Analogy test"
R("n_candidates", S, "against all other 334,008 word tokens", 334008, SPEC, "", "one(d.n_tokens)")
R("pairings", S, "averages up to 250 token-level instances", 250, status="manual",
  note="code constant (src/analysis/analogy.py, run_experiment_equiv_level); wording changes (revision notes 5.3)")
R("n_trials", S, "Each condition has 1,000 trials", 1000, EXPJ, "", "one(d.num_samples)")
R("seed", S, "(seed 42)", 42, EXPJ, "", "one(d.seed)")
R("n_boot", S, "2,000 bootstrap resamples of target words", 2000, status="manual",
  note="code constant (common.bootstrap_ci, n=2000)")
R("homophones_all", S, "Homophones ... changes past-tense results by less than 0.8 percentage points", 0.8, T1, "",
  "100 * d.lenient_minus_strict.max()", 1, "<=", status="draft, to change",
  note="the largest effect is exactly 0.8 points (Word, devoicing -> regular): write 'at most 0.8' (discrepancies D4)")

S = "Methods: Verb classes"
R("pairs_all", S, "classify 949 base-past tense verb pairs", 949, VC, "", "len(d)")
for k, (n, c, a) in enumerate([(787, "regular", None), (158, "regular", "T"), (415, "regular", "D"),
                               (214, "regular", "IH D"), (19, "semi_regular", None), (5, "devoicing", None),
                               (71, "vowel_change", None), (3, "suppletive", None), (64, "exclude", None)]):
    qq = f'past_class == "{c}"' + (f' and allomorph == "{a}"' if a else "")
    R(f"pairs_{c}{'_' + a.replace(' ', '') if a else ''}", S, f"{c}{' ' + a if a else ''} ({n} pairs)", n, VC, qq, "len(d)",
      note="excluded = auto-class 'check' (50) + the authors' exclusion list (14)" if c == "exclude" else "")

S = "Methods: Implementation notes"
R("gpu_gb", S, "a single 12 GB GPU", 12, status="manual", note="hardware (RTX 3080 Ti)")
R("run_minutes", S, "the new experiments took 36 minutes", 36, status="manual",
  note="wall clock of both analogy runs in outputs/past_tense/run_log.md; the experiment loops alone took "
       "12.1 + 15.3 = 27.4 min (runs/*/experiment_timings.csv)")
R("id_dropped", S, "silently dropping 64 of 230 such verbs", 64, OB, 'item.str.startswith("[ɪd] verbs whose")',
  "float(one(d.value).split()[0])", note="computed from the analogy inputs (not in the repo); committed table")
R("id_total", S, "64 of 230 such verbs", 230, OB, 'item.str.startswith("[ɪd] verbs whose")',
  "float(one(d.value).split()[2])")
R("flag_auto", S, "raised the Word model's mean rank for regular verbs from 5.1", 5.1, F9,
  cond("Word", "past regular (auto-class regular only)"), "one(d.mean_rank)", 1)
R("flag_pipeline", S, "... to 87", 87, F9, cond("Word", "past regular"), "one(d.mean_rank)")

# ============================================================================ Results
S = "Results: Reproduction"
R("repro_fig3", S, "All 8 cells of the original Figure 3", 8, F4, 'figure == "Fig. 3"', "d.ratio.between(0.5, 2).sum()")
R("repro_fig3_n", S, "All 8 cells", 8, F4, 'figure == "Fig. 3"', "len(d)")
R("repro_fig4", S, "41 of the 50 cells of their Figure 4", 41, F4, 'figure == "Fig. 4"', "d.ratio.between(0.5, 2).sum()")
R("repro_fig4_n", S, "of the 50 cells", 50, F4, 'figure == "Fig. 4"', "len(d)")
R("repro_ratio_word", S, "median ratio 0.94 for Word", 0.94, F4, 'model == "Word"', "d.ratio.median()", 2)
R("repro_ratio_w2v", S, "0.89 for Wav2Vec", 0.89, F4, 'model == "Wav2Vec"', "d.ratio.median()", 2)
for m, a, b, v, dec in [("Word", "NNS", "VBZ", 5.4, 1), ("Word", "VBZ", "VBZ", 6.3, 1),
                        ("Wav2Vec", "NNS", "VBZ", 58, 0), ("Wav2Vec", "VBZ", "VBZ", 38, 0)]:
    R(f"repro_{m}_{a}_{b}".lower(), S, f"an -s step taken from nouns worked on verbs ... ({m} {a} -> {b})", v, F2,
      f'model == "{m}" and src_inflection == "{a}" and tgt_inflection == "{b}"', "one(d.mean_rank)", dec)

S = "Results: Best layer (Figure 1)"
REG, IRR = "past regular (auto-class regular only)", "past irregular (no modals, be, homographs)"
LAYER_NOTE = ("Tanya's layer sweep (committed table). Each value is in her table, at a layer one LOWER than the "
              "draft says: the draft's text numbers the layers one too high (discrepancies D1)")
# (text as in the draft, value, space, condition, the sweep layer that holds the value)
for i, (t, v, m, c, layer) in enumerate([
        ("regular past, Word, layer 8 (the sweep's layer 7)", 1.9, "Word", REG, 7),
        ("regular past, Wav2Vec, layer 8 (the sweep's layer 7)", 4.2, "Wav2Vec", REG, 7),
        ("irregular, Word, best layer 9 (the sweep's layer 8)", 1338, "Word", IRR, 8),
        # the draft prints 1,520: the table has 1,519.499, rounded twice (1,519.5 -> 1,520); the paper should print 1,519
        ("irregular, Word, layer 8 (the sweep's layer 7; the draft prints 1,520, the table has 1,519.499)", 1519,
         "Word", IRR, 7),
        ("irregular, Wav2Vec, best layer 8 (the sweep's layer 7)", 1267, "Wav2Vec", IRR, 7),
        ("irregular, Wav2Vec, layer 9 (the sweep's layer 8)", 1721, "Wav2Vec", IRR, 8)]):
    R(f"layer_text_{i + 1}", S, t, v, LC, f"layer == {layer} and {cond(m, c)}", "one(d.mean_rank)",
      decimals=1 if v < 10 else 0, status="draft, to change", note=LAYER_NOTE)
# the best layers, as the final paper should state them (the draft says 8, 8, 9 and 8)
for m, c, best, draft in [("Word", REG, 7, 8), ("Wav2Vec", REG, 7, 8), ("Word", IRR, 8, 9), ("Wav2Vec", IRR, 7, 8)]:
    R(f"layer_best_{m}_{'irr' if 'irregular' in c else 'reg'}".lower(), S,
      f"best layer by mean rank: {m}, {c} (the draft says layer {draft})", best, LB, cond(m, c),
      "one(d.best_layer_mean_rank)", status="new",
      note="the corrected layer number for the final paper (discrepancies D1); layers are hidden_states[L], 0-11")
for m, c, v, dec in [("Word", "past regular (auto-class regular only)", 5.1, 1),
                     ("Word", "past irregular (no modals, be, homographs)", 1480, 0),
                     ("Wav2Vec", "past regular (auto-class regular only)", 7.1, 1),
                     ("Wav2Vec", "past irregular (no modals, be, homographs)", 1477, 0)]:
    R(f"layer8_main_{m}_{'irr' if 'irregular' in c else 'reg'}".lower(), S,
      f"layer 8 from the Figure 2 run (option for D1): {m}, {c}", v, F9, cond(m, c), "one(d.mean_rank)", dec,
      status="new", note="revision notes 5.2: quote every layer-8 number from one run")

S = "Results: Figure 2"
for m, vals in [("Word", [90, 87, 77, 25, 2]), ("Wav2Vec", [80, 78, 71, 19, 12])]:
    for c, v in zip(["plural NNS regular", "3sg VBZ regular", "past regular (auto-class regular only)",
                     "past irregular (no modals, be, homographs)", "random pair (→ NNS / VBZ)"], vals):
        R(f"fig2_{m}_{c.split()[0]}_{c.split()[1]}".lower(), S, f"bar label ({m}, {c})", v, F9, cond(m, c),
          "pct(d.top1)")
for c, nt, ni in [("plural NNS regular", 1000, 670), ("3sg VBZ regular", 985, 537),
                  ("past regular (auto-class regular only)", 886, 532),
                  ("past irregular (no modals, be, homographs)", 716, 95), ("random pair (→ NNS / VBZ)", 2000, 946)]:
    key = "_".join(c.split()[:2]).lower()
    R(f"fig2_trials_{key}", S, f"caption: trials ({c})", nt, F9, cond("Word", c), "one(d.n_trials)")
    R(f"fig2_targets_{key}", S, f"caption: target words ({c})", ni, F9, cond("Word", c), "one(d.n_items)")

S = "Results: The regular past is a shared step"
ci("shared_regular", S, "77% [74, 80] for the Word model", (77, 74, 80), F9,
   cond("Word", "past regular (auto-class regular only)"), "top1", note="also in the Abstract")
ci("shared_plural", S, "90% [88, 92] for plural", (90, 88, 92), F9, cond("Word", "plural NNS regular"), "top1",
   note="also in the Abstract (87-90%)")
ci("shared_3sg", S, "87% [85, 89] for verb -s", (87, 85, 89), F9, cond("Word", "3sg VBZ regular"), "top1",
   note="also in the Abstract (87-90%)")
R("allomorph_min", S, "transferred across the endings [t], [d] and [ɪd] (58-96%): lowest", 58, F7, 'model == "Word"',
  "100 * d.top1.min()")
R("allomorph_max", S, "(58-96%): highest", 96, F7, 'model == "Word"', "100 * d.top1.max()")
R("allomorph_id_weakest", S, "with steps into [ɪd] weakest: lowest cell has target [ɪd] (1 = yes)", 1, F7,
  'model == "Word"', 'float(d.loc[d.top1.idxmin(), "tgt"] == "[ɪd]")')
ci("shared_irregular", S, "irregular-to-irregular analogies reaching only 25% [21, 29]", (25, 21, 29), F9,
   cond("Word", "past irregular (no modals, be, homographs)"), "top1")
R("floor_w2v", S, "higher random-pair floor (12% vs. 2%): Wav2Vec", 12, F9, cond("Wav2Vec", "random pair (→ NNS / VBZ)"),
  "pct(d.top1)")
R("floor_word", S, "(12% vs. 2%): Word", 2, F9, cond("Word", "random pair (→ NNS / VBZ)"), "pct(d.top1)")
R("floor_w2v_regular", S, "Wav2Vec's random floor ... (13% for regular", 13, T1, q("Wav2Vec", "random_to_reg"), "pct(d.top1)")
R("floor_w2v_vowel", S, "2% for vowel-change targets)", 2, T1, q("Wav2Vec", "random_to_vowel_change"), "pct(d.top1)")

S = "Results: Robustness to the scoring rule (Table 1)"
for space, vals in [("Wav2Vec", [(4.8, 6.3), (1721, 1828), (1.7, 3.5), (5.0, 3.9), (911, 1424)]),
                    ("Word", [(4.4, 42.6), (1338, 2813), (0.4, 18.0), (1.6, 45.3), (11671, 23093)])]:
    for c, (add, mul), name in zip(["regular", "irregular", "plural", "3sg", "random"], vals,
                                   [REG, IRR, "plural NNS regular", "3sg VBZ regular", "random pair (→ NNS / VBZ)"]):
        for meth, v in [("add", add), ("mul", mul)]:
            method = f"3Cos{meth.title()}"
            R(f"table1_{space}_{c}_{meth}".lower(), S, f"Table 1: {space}, {c}, {method}", v,
              L678 + ("#3CosMul" if meth == "mul" else ""),
              f'layer == 8 and method == "{method}" and {cond(space, name)}', "one(d.mean_rank)",
              decimals=1 if v < 100 else 0,
              note="3CosMul: recomputed from Tanya's per-trial results (raw_results/)" if meth == "mul" else
                   "3CosAdd: Tanya's layer sweep, layer 8 (committed table; its per-trial files are not committed). "
                   "Differs from the Figure 2 run's layer 8 (D1)")

S = "Results: The regular step does not reach irregular verbs (Figure 3)"
ci("fig3_regular", S, "applying the regular past-tense step reached 78% [75, 81]", (78, 75, 81), T1,
   q("Word", "reg_to_reg"), "top1")
R("fig3_nostep_regular", S, "50% of these pasts were already the nearest word to their base", 50, T7,
  'model == "Word" and target_class == "regular"', "pct(d.zero_offset_top1)")
ci("fig3_gain_regular", S, "so the step added 28 points [24, 32]", (28, 24, 32), T7,
   'model == "Word" and target_class == "regular"', ("step_minus_zero", "diff_lo", "diff_hi"))
R("fig3_at_most_4", S, "for irregular targets, it added at most 4 points", 4, T7,
  'model == "Word" and target_class != "regular"', "100 * d.step_minus_zero.max()", 0, "<=", status="draft, to change",
  note="true for the paper's probe only (+4.5, semi-regular); with seeds 1 and 2 devoicing gains about 20 (D3). "
       "Also in the Abstract and the Discussion")
for c, step, zero in [("semi_regular", 4, 0), ("devoicing", 43, 40), ("vowel_change", 14, 13), ("suppletive", 0, None)]:
    R(f"fig3_step_{c}", S, f"{c}: {step}% with the step", step, T1, q("Word", f"reg_to_{c}"), "pct(d.top1)")
    if zero is not None:
        R(f"fig3_nostep_{c}", S, f"{c}: vs. {zero}% without the step", zero, T7,
          f'model == "Word" and target_class == "{c}"', "pct(d.zero_offset_top1)")
for m, vals in [("Word", [78, 4, 43, 14, 0]), ("Wav2Vec", [73, 6, 47, 7, 0])]:
    for (c, e), v in zip(CLASSES, vals):
        R(f"fig3_bar_{m}_{c}".lower(), "Results: Figure 3", f"bar label (a): {m}, {c}", v, T1, q(m, f"reg_to_{e}"),
          "pct(d.top1)")
for (c, e), v in zip(CLASSES, [560, 19, 5, 71, 2]):
    R(f"fig3_verbs_{c}", "Results: Figure 3", f"axis label: {v} verbs ({c})", v, T1, q("Word", f"reg_to_{e}"),
      "one(d.n_target_verbs)")
ci("fig3_gain_w2v", S, "Raw Wav2Vec showed the same pattern (+13 points [9, 16] for regular targets", (13, 9, 16), T7,
   'model == "Wav2Vec" and target_class == "regular"', ("step_minus_zero", "diff_lo", "diff_hi"))
ci("semi_to_semi", S, "semi-regular to semi-regular reached 27% [19, 34]", (27, 19, 34), T1,
   q("Word", "semi_regular_to_semi_regular"), "top1")
R("semi_from_regular", S, "against 4% from regular verbs", 4, T1, q("Word", "reg_to_semi_regular"), "pct(d.top1)")

S = "Results: Diagnosis"
R("pilot_now", S, "Regular-to-regular accuracy matches our earlier pilot (78%", 78, T1, q("Word", "reg_to_reg"), "pct(d.top1)")
R("pilot_then", S, "vs. 77%)", 77, F9, cond("Word", "past regular (auto-class regular only)"), "pct(d.top1)")
R("word_floors", S, "every Word random-pair floor is at most 2%", 2, T1,
  'model == "Word" and experiment.str.startswith("random_to")', "100 * d.top1.max()", 0, "<=",
  note="largest: random -> devoicing, 2.2%")
ci("bin_adds_td", S, "two bins ... still produced low accuracy: 12% [5, 21] (adds [t]/[d])", (12, 5, 21), T2,
   'model == "Word" and kind == "transfer" and bin.str.contains("adds a t/d")', ("top1_verb_weighted", "lo", "hi"))
ci("bin_no_stop", S, "and 14% [9, 21] (no added stop)", (14, 9, 21), T2,
   'model == "Word" and kind == "transfer" and bin.str.contains("no added stop")', ("top1_verb_weighted", "lo", "hi"))
R("homophones_fig3", S, "Scoring homophones as correct changes no cell by more than 0.4 points", 0.4, T1,
  'experiment.str.startswith("reg_to_")', "100 * d.lenient_minus_strict.max()", 1, "<=",
  note="Figure 3 cells (regular step to each class), both spaces")
R("n_devoicing", S, "the classes contain just 5", 5, T1, q("Word", "reg_to_devoicing"), "one(d.n_target_verbs)")
R("n_suppletive", S, "and 2 verbs", 2, T1, q("Word", "reg_to_suppletive"), "one(d.n_target_verbs)")

S = "Results: Where the regular step lands"
ci("lands_td", S, "66% [58, 73] of the Word model's errors ended in [t] or [d]", (66, 58, 73), T4,
   q("Word", "reg_to_vowel_change"), "share_ends_td")
ci("lands_td_random", S, "against 28% [25, 32] with a random step", (28, 25, 32), T4,
   q("Word", "random_to_vowel_change"), "share_ends_td")
R("lands_td_lexicon", S, "and 26% of all tokens", 26, T4, q("Word", "reg_to_vowel_change"),
  "pct(d.lexicon_share_ends_td_tokens)")
R("lands_td_w2v", S, "raw wav2vec shifted much less (24%", 24, T4, q("Wav2Vec", "reg_to_vowel_change"), "pct(d.share_ends_td)")
R("lands_td_w2v_random", S, "vs. 18%)", 18, T4, q("Wav2Vec", "random_to_vowel_change"), "pct(d.share_ends_td)")
R("lands_base_td", S, "Only 6% of errors were the exact base plus [t]/[d]", 6, T4, q("Word", "reg_to_vowel_change"),
  "pct(d.share_base_plus_td)", status="draft, to change",
  note="add the breakdown and the availability result (revision notes 5.1, D2). Also in the Discussion")
for base, past, n, total, k in [("catch", "caught", 22, 42, 1), ("come", "came", 6, 11, 1), ("build", "built", 66, 201, 1),
                                ("think", "thought", 27, 58, 1), ("feel", "felt", 34, 51, 2), ("be", "was", 206, 335, 1)]:
    qq = f'model == "Word" and base == "{base}" and past == "{past}" and experiment.str.startswith("reg_to_")'
    R(f"table2_{base}_landed", "Results: Table 2", f"{base} -> {past}: trials that landed on the word shown", n, T3, qq,
      " + ".join(f"one(d.wrong{i}_n)" for i in range(1, k + 1)))
    R(f"table2_{base}_trials", "Results: Table 2", f"{base} -> {past}: trials", total, T3, qq, "one(d.n_trials)")

S = "Results: False friends analysis (Figure 4)"
# Nigel's notebooks/geometry/ablaut_analogy.ipynb writes these two files. The counts do not depend on the probe; the
# median ranks do, and the committed ranks come from Bart's test-clean probe, not the one behind the paper's Figure 4.
AB, ABJ = "results/false_friends/ablaut/ff_ablaut_ranks.csv", "results/false_friends/ablaut/ff_ablaut_ranks.json"
SAME, DIFF = 'condition.str.endswith("(same vowel)")', 'condition.str.endswith("(diff. vowel)")'
size = lambda f: f'd.groupby("condition").size().{f}()'
R("fig4_1", S, "types with at least five tokens (test-clean)", 1292, ABJ, "", "one(d.n_types)")
R("fig4_2", S, "ablaut pairs", 12, AB, 'source == "ablaut"', 'len(d[["a", "b"]].drop_duplicates())')
R("fig4_3", S, "ablaut alternations", 11, AB, 'source == "ablaut"', "d.source_alternation.nunique()")
R("fig4_4", S, "false-friend pairs", 8, AB, 'target == "false friend"', 'len(d[["c", "d"]].drop_duplicates())')
R("fig4_5", S, "false-friend alternations", 6, AB, 'target == "false friend"', "d.target_alternation.nunique()")
R("fig4_6", S, "same-alternation trials, min", 2, AB, SAME, size("min"))
R("fig4_7", S, "same-alternation trials, max", 10, AB, SAME, size("max"))
R("fig4_8", S, "other conditions' trials, min", 52, AB, DIFF, size("min"))
R("fig4_9", S, "other conditions' trials, max", 130, AB, DIFF, size("max"))
R("fig4_10", S, "regular steps on ablaut targets, trials", 312, AB, 'condition == "regular → ablaut"', "len(d)")
R("fig4_11", S, "random steps, trials", 1000, AB, 'condition == "random → ablaut"', "len(d)")
R("fig4_12", S, "same vowel: n, min", 4, AB, SAME + ' and condition.str.contains("false friend")', size("min"))
R("fig4_13", S, "same vowel: n, max", 10, AB, SAME + ' and condition.str.contains("false friend")', size("max"))
PROBE_NOTE = ("needs Nigel's test-clean probe: the committed ranks come from Bart's test-clean probe (checkpoint 5200, "
              "see ff_ablaut_ranks.json), which gives 4.5 and 5 / 13 to 32 / 71.5")
R("fig4_14", S, "median rank, ablaut and regular steps", 5, AB,
  'condition in ["ablaut → ablaut (diff. vowel)", "regular → ablaut"]',
  '(lambda m: m.iloc[0] if m.nunique() == 1 else float("nan"))(d.groupby("condition")["rank"].median())',
  status="waiting: Nigel", note=PROBE_NOTE)
R("fig4_15", S, "median rank, false friends, min", 14.5, AB, DIFF + ' and condition.str.contains("false friend")',
  'd.groupby("condition")["rank"].median().min()', decimals=1, status="waiting: Nigel", note=PROBE_NOTE)
R("fig4_16", S, "median rank, false friends, max", 34, AB, DIFF + ' and condition.str.contains("false friend")',
  'd.groupby("condition")["rank"].median().max()', status="waiting: Nigel", note=PROBE_NOTE)
R("fig4_17", S, "median rank, random steps", 86.5, AB, 'condition == "random → ablaut"', 'd["rank"].median()',
  decimals=1, status="waiting: Nigel", note=PROBE_NOTE)

# ============================================================================ new numbers (revision notes)
S = "new: 5.1 regularization availability"
W = q("Word", "reg_to_vowel_change")
R("avail_misses", S, "of 859 misses", 859, T8S, W, "one(d.n_wrong)", status="new")
R("avail_share", S, "6.1% [2.5, 10.3] of misses are base + [t]/[d]/[ɪd]", 6.1, T8S, W, "pct(d.share_wrong_base_plus_td)", 1,
  status="new")
R("avail_any", S, "For only 19 of the 71 vowel-change verbs does any word sound like the base plus [t], [d] or [ɪd]",
  19, T8S, W, "one(d.n_pairs_avail_pron_any_td)", status="new")
R("avail_total", S, "of the 71 vowel-change verbs", 71, T8S, W, "one(d.n_target_pairs)", status="new")
R("avail_predicted", S, "with the allomorph phonology predicts: 15 of 71", 15, T8S, W,
  "one(d.n_pairs_avail_pron_predicted)", status="new")
R("avail_spelling", S, "spelled as a regularization: 12 of 71", 12, T8S, W, "one(d.n_pairs_avail_spelling)", status="new")
ci("avail_rate", S, "For those verbs, 21% [11, 33] of the regular step's misses landed on that form", (21, 11, 33), T8S, W,
   ("pron_any_td_avail_share_wrong_regularized", "pron_any_td_avail_share_wrong_regularized_lo",
    "pron_any_td_avail_share_wrong_regularized_hi"), status="new")
R("avail_rate_n", S, "of 244 misses", 244, T8S, W, "one(d.pron_any_td_avail_n_wrong)", status="new")
R("avail_random", S, "against 0% from a random source pair", 0, T8S, q("Word", "random_to_vowel_change"),
  "pct(d.pron_any_td_avail_share_wrong_regularized)", status="new")
R("avail_random_n", S, "(277 misses)", 277, T8S, q("Word", "random_to_vowel_change"), "one(d.pron_any_td_avail_n_wrong)",
  status="new")
ci("avail_td_with", S, "72% of misses ended in [t]/[d] when one existed", (72, 59, 84), T8S, W,
   ("pron_any_td_avail_share_wrong_ends_td", "pron_any_td_avail_share_wrong_ends_td_lo",
    "pron_any_td_avail_share_wrong_ends_td_hi"), status="new")
ci("avail_td_without", S, "and 64% when none did", (64, 55, 73), T8S, W,
   ("pron_any_td_unavail_share_wrong_ends_td", "pron_any_td_unavail_share_wrong_ends_td_lo",
    "pron_any_td_unavail_share_wrong_ends_td_hi"), status="new")
for key, words, n, what in [("unrelated", ["see", "bear", "win"], 16, "unrelated words (seed, bared, wind)"),
                            ("accepted", ["crow", "dive", "speed", "wake"], 24, "accepted alternative pasts (crowed, dived, speeded, waked)"),
                            ("overreg", ["come", "ring", "throw"], 12, "true overregularizations (comed, ringed, throwed)")]:
    R(f"breakdown_{key}", S, f"the 52 base + [t]/[d] misses: {n} {what}", n, T8, W,
      f"d[d.base.isin({words})].n_wrong_base_plus_td_t4.sum()", status="new",
      note="which word is an accepted past or unrelated is a judgment (docs/discrepancies.md D2); the counts are computed")
R("breakdown_total", S, "the 52 base + [t]/[d] misses", 52, T8, W, "d.n_wrong_base_plus_td_t4.sum()", status="new")

S = "new: 6.1 probe seeds"
for seed, step, mp in [("1", 3600, 0.83), ("2", 4400, 0.84)]:
    R(f"seed{seed}_step", S, f"seed {seed}: best step", step, T9, f'probe_seed == "{seed}"', "one(d.best_step)", status="new")
    R(f"seed{seed}_map", S, f"seed {seed}: validation mAP", mp, T9, f'probe_seed == "{seed}"', "one(d.val_mAP)", 2,
      status="new")
R("seeds_map_min", S, "mAP 0.83-0.84 across three runs: lowest", 0.83, T9, 'probe_seed == "min"', "one(d.val_mAP)", 2,
  status="new")
R("seeds_map_max", S, "0.83-0.84: highest", 0.84, T9, 'probe_seed == "max"', "one(d.val_mAP)", 2, status="new")
R("seeds_reg_min", S, "Regular-to-regular accuracy was 78-80%: lowest", 78, T9, 'probe_seed == "min"',
  "pct(d.reg_to_reg_top1)", status="new")
R("seeds_reg_max", S, "78-80%: highest", 80, T9, 'probe_seed == "max"', "pct(d.reg_to_reg_top1)", status="new")
R("seeds_gain_min", S, "the regular step's gain ... was 28-32 points: lowest", 28, T9, 'probe_seed == "min"',
  "pct(d.gain_regular)", status="new")
R("seeds_gain_max", S, "28-32 points: highest", 32, T9, 'probe_seed == "max"', "pct(d.gain_regular)", status="new")
R("seeds_gain_ci_low", S, "with every CI above zero: lowest lower bound (> 0)", 0, T9,
  'probe_seed in ["42", "1", "2"]', "100 * d.gain_regular_lo.min()", 0, ">=", status="new")
R("seeds_semi_1", S, "the semi-regular gain of 4 points with our main probe was -5", -5, T9, 'probe_seed == "1"',
  "pct(d.gain_semi_regular)", status="new")
R("seeds_semi_2", S, "and -6 with the others", -6, T9, 'probe_seed == "2"', "pct(d.gain_semi_regular)", status="new")
R("seeds_semi_42", S, "the semi-regular gain of 4 points with our main probe", 4, T9, 'probe_seed == "42"',
  "pct(d.gain_semi_regular)", status="new")
R("seeds_devoicing_min", S, "devoicing (5 verbs) varied between +3", 3, T9, 'probe_seed == "min"', "pct(d.gain_devoicing)",
  status="new")
R("seeds_devoicing_max", S, "and +20 points", 20, T9, 'probe_seed == "max"', "pct(d.gain_devoicing)", status="new")
R("seeds_td_min", S, "vowel-change misses ending in [t]/[d]: lowest (about two thirds)", 65, T9, 'probe_seed == "min"',
  "pct(d.vowel_change_errors_ending_td)", status="new")
R("seeds_td_max", S, "vowel-change misses ending in [t]/[d]: highest", 67, T9, 'probe_seed == "max"',
  "pct(d.vowel_change_errors_ending_td)", status="new")
R("seeds_base_td_min", S, "6-8% base + [t]/[d] misses: lowest", 6, T9, 'probe_seed == "min"',
  "pct(d.vowel_change_errors_base_plus_td)", status="new")
R("seeds_base_td_max", S, "6-8%: highest", 8, T9, 'probe_seed == "max"', "pct(d.vowel_change_errors_base_plus_td)",
  status="new")

S = "new: 5.5 last-third pooling"
L = 'pooling == "mean of last third" and target_class == "regular"'
R("pool_regular", S, "lowered accuracy in every condition (regular targets 33%", 33, T10, L, "pct(d.top1)", status="new")
R("pool_nostep", S, "no-step baseline 12%)", 12, T10, L, "pct(d.no_step_top1)", status="new")
ci("pool_gain", S, "The regular step still added 22 points [18, 26]", (22, 18, 26), T10, L, "gain", status="new")
R("pool_irregular_gain", S, "and it added nothing for any irregular class (largest gain, points)", 0.6, T10,
  'pooling == "mean of last third" and target_class != "regular"', "100 * d.gain.max()", 1, "<=", status="new")
R("pool_every_worse", S, "lowered accuracy in every condition (largest change, points; must be < 0)", 0, T10, "",
  '100 * (d[d.pooling == "mean of last third"].top1.to_numpy() - d[d.pooling == "mean (paper)"].top1.to_numpy())'
  '[[0, 1, 2, 3]].max()', 1, "<=", status="new", note="suppletive is 0 in both and left out")
LT = 'pooling == "mean of last third" and target_class != "suppletive"'
R("pool_floor_min", S, "Random-pair floors with the last third: 0.6%", 0.6, T10, LT, "100 * d.random_floor_top1.min()", 1,
  status="new", note="suppletive (2 verbs) left out: its floor is 0 with either pooling")
R("pool_floor_max", S, "to 3.0%", 3.0, T10, LT, "100 * d.random_floor_top1.max()", 1, status="new")

S = "new: regular-ending false friends (Bart, 3 Dec)"
for e, real, ffv, n in [("[d]", (24, 17, 29), (15, 7, 23), 9), ("[t]", (28, 18, 39), (-26, -35, -18), 33),
                        ("[ɪd]", (31, 24, 38), (8, -1, 16), 4)]:
    k = {"[d]": "d", "[t]": "t", "[ɪd]": "id"}[e]
    ci(f"ffre_real_{k}", S, f"gain of a real-verb step on real {e} targets", real, FFC,
       f'model == "Word" and ending == "{e}" and direction == "real any-ending src -> real {e}"', "gain", status="new")
    ci(f"ffre_ff_{k}", S, f"gain of a false-friend {e} step on real {e} targets", ffv, FFC,
       f'model == "Word" and ending == "{e}" and direction == "FF src -> real {e}"', "gain", status="new",
       note="[ɪd]: 4 pairs, descriptive" if k == "id" else "")
    R(f"ffre_pairs_{k}", S, f"{e} false-friend pairs", n, FFS,
      f'model == "Word" and ending == "{e}" and step_source == "false friend (coal : cold)"', "one(d.n_sources)",
      status="new")
    R(f"ffre_items_{k}", S, f"{e} false-friend pairs kept in the reviewed item list", n, FFI,
      f'ending == "{ {"d": "D", "t": "T", "id": "IH D"}[k] }" and keep', "len(d)", status="new")
R("ffre_align_ff_t", S, "offset alignment with the real-verb mean offset: [t] false friends 0.12", 0.12, FFA,
  'ending == "T" and kind == "false friend"', "d.cos.median()", 2, status="new", note="median over pairs")
R("ffre_align_real_t", S, "against 0.88 for real [t] verbs", 0.88, FFA, 'ending == "T" and kind == "real verb"',
  "d.cos.median()", 2, status="new", note="median over pairs")
R("ffre_homophones", S, "missed aligns better than mist in 6", 6, FFH, "", "(d.align_past > d.align_ff).sum()",
  status="new")
R("ffre_homophones_n", S, "of 6 pairs", 6, FFH, "", "len(d)", status="new")


def main():
    ids = [r["id"] for r in rows]
    dup = {i for i in ids if ids.count(i) > 1}
    assert not dup, f"duplicate ids: {dup}"
    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT.relative_to(REPO).as_posix()}: {len(rows)} numbers")


if __name__ == "__main__":
    main()
