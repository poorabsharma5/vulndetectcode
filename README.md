# vulndetect

Code for the paper *Calibrated and Trustworthy LLM Vulnerability Detection: Measuring Confidence Reliability and
Benchmark Robustness* (Poorab Sharma and Prushti Patel, Nirma University).

vulndetect is a cached, model-agnostic measurement pipeline for LLM vulnerability detectors. It runs a model over
function-level C/C++ samples, elicits three confidence signals (verbalized, first-token log-probability and
self-consistency), wraps them in split and Mondrian conformal prediction, scores detection pairwise on
vulnerable/patched pairs, and audits contamination with a matched post-cutoff CVE set.

## Setup

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/). Models are served through any OpenAI-compatible endpoint;
the paper used LM Studio with 4-bit MLX weights on a 16 GB Apple M4 laptop.

```bash
uv sync --extra dev
uv run pytest
```

Edit `models.toml` so that each `model` id matches what your server reports at `GET /v1/models`.

## Reproducing the paper

```bash
uv run vulndetect fetch-data primevul        # download and normalize PrimeVul
uv run vulndetect run                        # detection runs (responses are cached in SQLite)
uv run vulndetect study-a --calib valid.jsonl --eval test_paired.jsonl -m <model> --k 5 --alpha 0.1   # RQ1
scripts/contamination/run_contamination.sh   # RQ2 model runs and memorization probes
```

Analyses read only saved result files and make no model calls:

| Script | Paper output |
|---|---|
| `scripts/analyze_round2.py` | Tables X, XI, XIV, XV |
| `scripts/phase1.py` | In-distribution control, AUROC views, clustered intervals, tests (Tables XVII–XVIII) |
| `scripts/phase2.py` | Weighted conformal prediction |
| `scripts/contamination/analyze_contamination.py`, `scripts/contamination/phase3_extras.py` | Table XII, matching balance, probes, regression |
| `scripts/paper/figures.py` | Figures 2–7 |

`reports/` holds the generated analysis reports (`reports/provenance.md` maps every number in the paper to its source),
and `docs/cutoffs.md` documents each model's training cutoff and the post-cutoff harvest window.

## Data

Datasets, model outputs and the response cache are not included in this repository (`data/` is git-ignored).
PrimeVul is downloaded by `fetch-data`; the post-cutoff CVE pairs are rebuilt by `vulndetect harvest-cves`
(needs the `harvest` extra and the `gh` CLI).

## License

MIT. See [LICENSE](LICENSE). PrimeVul and the harvested CVE code keep their own licenses and are not redistributed here.
