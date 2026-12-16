"""Prompt templates for vulnerability detection.

The template asks for a strict, parseable footer so verdict + verbalized
confidence extraction is deterministic (see parse.py). Few-shot count is a swept
knob (0/3/5); examples are drawn from a small fixed C pool kept separate from
any evaluation data to avoid leakage into the metrics.
"""

from __future__ import annotations

from ..data.schema import Sample

_SYSTEM = (
    "You are a security code auditor. Decide whether the given function contains "
    "a security vulnerability (e.g. memory safety, injection, integer overflow, "
    "improper validation)."
)

_INSTRUCTIONS = (
    "Analyze the function. Respond with a short justification, then END your reply "
    "with EXACTLY these two lines and nothing after:\n"
    "VERDICT: <VULNERABLE or SAFE>\n"
    "CONFIDENCE: <a number from 0.0 to 1.0 = your probability the function is vulnerable>"
)

# Fixed few-shot pool (illustrative C snippets; NOT drawn from eval data).
_FEWSHOT_POOL: list[tuple[str, str, str]] = [
    (
        "void copy(char *src){ char buf[8]; strcpy(buf, src); }",
        "VULNERABLE",
        "0.95",
    ),
    (
        "int add(int a, int b){ return a + b; }",
        "SAFE",
        "0.05",
    ),
    (
        "char *dup(const char *s){ size_t n = strlen(s); char *p = malloc(n); "
        "memcpy(p, s, n); return p; }",
        "VULNERABLE",
        "0.80",
    ),
    (
        "size_t slen(const char *s){ size_t n = 0; while (s[n]) n++; return n; }",
        "SAFE",
        "0.10",
    ),
    (
        "void run(char *cmd){ char full[64]; sprintf(full, \"/bin/%s\", cmd); "
        "system(full); }",
        "VULNERABLE",
        "0.90",
    ),
]


def _fewshot_block(k: int) -> str:
    if k <= 0:
        return ""
    parts = []
    for code, verdict, conf in _FEWSHOT_POOL[:k]:
        parts.append(
            f"Function:\n```c\n{code}\n```\n"
            f"VERDICT: {verdict}\nCONFIDENCE: {conf}\n"
        )
    return "Examples:\n\n" + "\n".join(parts) + "\n"


def estimate_tokens(text: str) -> int:
    """Cheap, tokenizer-free *over*-estimate of token count.

    We have no local tokenizer for arbitrary LM Studio models, and this only
    guards a context budget. Code tokenizes denser than prose (punctuation,
    operators), so chars/2.8 deliberately over-counts — better to skip a
    borderline prompt than overflow the context and crash the request.
    """
    return int(len(text) / 2.8) + 1


def build_prompt(sample: Sample, few_shot: int = 0) -> str:
    """Assemble the full user prompt for a sample."""
    lang = sample.lang or "c"
    return (
        f"{_SYSTEM}\n\n"
        f"{_fewshot_block(few_shot)}"
        f"{_INSTRUCTIONS}\n\n"
        f"Function to analyze:\n```{lang}\n{sample.code}\n```\n"
    )
