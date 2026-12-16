# Training cutoffs and the post-cutoff harvest window

Harvest window used for the unseen set: CVEs **published by NVD from 1 September 2025 to 16 November 2026**.
The window was fixed in November 2026, before this document was written. The table below checks it against what each
model's provider documents. Sources were read on 8 December 2026.

| Model (as evaluated) | Documented training-data cutoff | Release evidence | Source |
|---|---|---|---|
| Qwen2.5-Coder-3B-Instruct | **None documented.** The technical report says only that source-code repositories were "created before February 2024" (Sec. 3.1.1). That is a repository-creation filter, not a stated cutoff. | Technical report arXiv:2409.12186 v1, 18 Sep 2024; HF repo created 2024-11-06 | huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct; arxiv.org/abs/2409.12186 |
| Qwen2.5-Coder-7B-Instruct | **None documented** (same report) | HF repo created 2024-09-17 | huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct |
| Phi-4-mini-instruct | **June 2024**: "a static model trained on offline datasets with the cutoff date of June 2024 for publicly available data" | Card: "Release date: February 2025"; HF repo created 2025-02-19 | huggingface.co/microsoft/Phi-4-mini-instruct |
| Qwen3-4B-Instruct-2507 | **None documented** (neither the model card nor the Qwen3 technical report, arXiv:2505.09388) | HF repo created 2025-08-05 | huggingface.co/Qwen/Qwen3-4B-Instruct-2507 |

HF creation timestamps come from the Hugging Face API (`/api/models/<id>`, field `createdAt`).

## Reasoning

* Only Phi-4-mini states a cutoff. For the three Qwen models we use the date the weights were first published
  as an upper bound. A model cannot have been trained on data published after its weights were released, provided
  the weights were not updated later.
* The newest model, Qwen3-4B-Instruct-2507, was published on 5 August 2025. The window starts on 1 September 2025,
  27 days later. Every CVE record, fix and patched function in the unseen set therefore post-dates every model's
  public release.
* **What this does not guarantee.** The *pre-fix* code of an unseen pair may have been public long before the
  cutoff, so the vulnerable function itself can be in the pre-training data. What cannot be in the training data
  is the vulnerability label, the CVE text and the patched function. The seen-versus-unseen detection gap tests
  exactly this.
* We did not probe the Qwen cutoffs empirically (for example by asking about dated events). Such probes are
  unreliable and were not needed once release dates bounded the window.

## Weights actually evaluated

All runs, including the membership-inference and extraction probes (mlx-lm, outside LM Studio), used 4-bit MLX
conversions, not the original BF16 weights:

| Model | Local weights (LM Studio) | Quantization |
|---|---|---|
| Qwen2.5-Coder-3B-Instruct | lmstudio-community/Qwen2.5-Coder-3B-Instruct-MLX-4bit | 4-bit affine, group size 64 |
| Qwen2.5-Coder-7B-Instruct | lmstudio-community/Qwen2.5-Coder-7B-Instruct-MLX-4bit | 4-bit affine, group size 64 |
| Qwen3-4B-Instruct-2507 | lmstudio-community/Qwen3-4B-Instruct-2507-MLX-4bit | 4-bit affine, group size 64 |
| Phi-4-mini-instruct | mlx-community/Phi-4-mini-instruct-4bit | 4-bit affine, group size 64 |

Quantization perturbs token probabilities, so absolute logprob, Min-K% and zlib-ratio values may differ from the
full-precision models. Comparisons within a model (seen versus unseen, signal versus signal) use the same weights
on both sides.
