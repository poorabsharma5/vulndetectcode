# Where every number in the paper comes from

Paper: `research paper (filled).docx`, built by `python3 scripts/paper/update_paper_final.py` from the frozen
November version `research paper (filled) v3.docx`. The builder reads every result number from the JSON files below;
none is typed by hand. Run order (no model calls, cache read-only):

```
.venv/bin/python scripts/analyze_round2.py                       # -> data/results/round2_analysis.json
.venv/bin/python scripts/contamination/analyze_contamination.py  # -> data/results/contamination_analysis.json
.venv/bin/python scripts/phase1.py                               # -> data/results/phase1_metrics.json, reports/phase1.md
.venv/bin/python scripts/phase2.py                               # -> data/results/phase2_metrics.json, reports/phase2.md
.venv/bin/python scripts/contamination/phase3_extras.py          # -> data/results/phase3_metrics.json, reports/phase3.md
python3 scripts/paper/figures.py                                 # -> data/results/figures/*.png
python3 scripts/paper/update_paper_final.py                      # -> research paper (filled).docx
.venv/bin/python scripts/replay_headline.py                      # cache-only replay check of S2 accuracy / PA
.venv/bin/python -m pytest -q                                    # 35 tests
```

| Paper item | Numbers | Source file (key) | Produced by |
|---|---|---|---|
| Abstract, Sec. 1.2 | pair count, accuracy and PA ranges, AUROC range, coverage, Δ range, harvest counts | round2_analysis.json, phase1_metrics.json, contamination_analysis.json | builder `revise()` |
| Sec. 1.2 | unit-test count | `pytest --collect-only` at build time | builder `load_all()` |
| Sec. 2.7, Table 1 rows [45]–[47] | figures quoted from the three 2026 preprints | the papers themselves (arXiv 2606.20502, 2610.21248, 2611.06373), read 8 Dec 2026 | manual, verified from source |
| Table 2, Sec. 4.1 | split sizes, CWE counts | data/processed/primevul/*.jsonl | unchanged from November paper |
| Table 3, Sec. 4.1 "Composition of S1 and S3" | commits per class | phase1_metrics.json `slice_composition` | scripts/phase1.py |
| Sec. 4.2, docs/cutoffs.md | quantization, release dates | ~/.lmstudio/models/*/config.json; HF API `createdAt`; model cards | manual lookup, recorded in docs/cutoffs.md |
| Tables 7, 8, 9, 15 | ECE, Brier, AUROC, T, coverage, abstention (S3 → S4) | round2_analysis.json `[model].studyA` | scripts/analyze_round2.py (unchanged values) |
| Finding 1 | within-pair AUROC range, S3 AUROC range | phase1_metrics.json `models[*].auroc` | scripts/phase1.py |
| Sec. 5.3 "In-distribution control", Fig. 3, Table 17 | coverage / abstention over 1,000 splits, S3-fitted coverage on the same halves | phase1_metrics.json `models[*].control` | scripts/phase1.py |
| Sec. 5.3 "Weighted conformal" | SMD S3 vs S4, effective n, weighted coverage | phase2_metrics.json | scripts/phase2.py |
| Sec. 6.1 | funnel counts | data/processed/postcutoff/pairs.funnel.json | harvester (November) |
| Sec. 6.1 | SMDs before / after matching, overlap with PrimeVul | phase3_metrics.json `balance`, `overlap_with_primevul` | scripts/contamination/phase3_extras.py |
| Table 10, Table 11, Fig. 4, Fig. 5, Finding 5 | 3B S1 / S2 accuracy, F1, PA, categories, clustered CIs | round2_analysis.json `qwen2.5-coder-3b` | scripts/analyze_round2.py |
| Finding 5 | identical-confidence count among same-verdict pairs | eval_qwencoder3b_paired.jsonl | builder `load_all()` |
| Finding 6, Sec. 8 | precision at the 2.2% base rate | phase1_metrics.json `precision_at_base_rate` | scripts/phase1.py |
| Table 12 (Δ, β), Fig. 6, Findings 8–9 | Δ with clustered CI; MIA AUROC with CI; extraction; β with clustered SE | phase1_metrics.json `contamination_gap`; phase3_metrics.json `models`; contamination_analysis.json | scripts/phase1.py, phase3_extras.py, analyze_contamination.py |
| Table 12 (accuracy, PA, zlib, TF-IDF) | seen / unseen accuracy and PA, zlib AUROC, TF-IDF | contamination_analysis.json | scripts/contamination/analyze_contamination.py |
| Sec. 6.3 label quality, Sec. 9 | hand check: 3/30 mislabelled, CI, Δ without them | data/processed/postcutoff/verify_sample.csv (authors' verdicts); phase3_metrics.json `human_check` | scripts/contamination/phase3_extras.py |
| Table 13 | headline measurements | round2_analysis.json, phase1_metrics.json, phase3_metrics.json | builder |
| Table 14, Fig. 7, Findings 10–11 | S1 / S2 per model, PA, P-R, same verdict, clustered CIs | round2_analysis.json | scripts/analyze_round2.py |
| Findings 10, 13, Table 18 | McNemar, permutation, label-swap p-values (Holm) | phase1_metrics.json `tests` | scripts/phase1.py |
| Finding 13 | clustered AUROC CIs, 7B within-pair AUROC | phase1_metrics.json `models[*].auroc.selfcons.S4` | scripts/phase1.py |
| Finding 13 (unanimity rates) | 38–60%, 38–51% | studyA_<model>_eval.jsonl | scripts/paper/update_paper_sc.py (November, unchanged) |
| Finding 14, Sec. 8 cost paragraph | tokens, hours | overnight logs (November) | unchanged |
| Table 16 | confusion matrices | round2_analysis.json `S1`/`S2_full` tp/fp/tn/fn | unchanged (per-function counts are not affected by pairing) |
| Fig. 2 | reliability bins | studyA_pilot-local_{calib,eval}.jsonl | scripts/paper/figures.py |
| Table 19 | analysis status | this document and reports/phase1–3.md | builder |
