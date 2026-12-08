# Discrepancies found during the final-paper work

Every number that differs from the reviewed draft, or from a committed table, is recorded here, together with what was done about it. Committed results are never changed silently (handoff §1).

| # | Found | What differs | Where | Status |
|---|---|---|---|---|
| D1 | 2026-12-08 | Layer-8 same-class mean ranks. Our main run (`table9`, Figure 2 trials): Word 5.1 / 1,480, Wav2Vec 7.1 / 1,477. Draft Table 1: 4.4 / 1,338 and 4.8 / 1,721. Draft text: 1.9 / 1,520 and 4.2 / 1,267. The text's "layer 9" equals Table 1's "layer 8". | `docs/layer8_reconciliation.md` | Open: needs Tanya's sweep code and table. The irregular gaps are within our 95% CIs; the text's Word regular 1.9 is not. Nothing changed. |
| D2 | 2026-12-08 | Not a changed number, but a caveat on reading `t4_overreg_proxy.csv`. The "base + t/d" share also counts unrelated words that sound like base + t/d. Wav2Vec regular → suppletive is 21.6%, and all of it is *beat* (be + t). Word regular → vowel change is 6.1%, and 7 of those 52 misses are *seed* (see + d) and 3 are *wind* (win + d). | `outputs/final/tables/t8_vocab_availability*.csv`, `paper/revision_notes.md` §5.1 | For Bart: do not cite the suppletive cell as regularization. The 6% itself is reproduced exactly. |
