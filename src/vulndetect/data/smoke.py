"""Tiny hand-made C samples to validate the harness without any dataset.

Six functions as three vulnerable/patched pairs (buffer overflow, format-string,
integer-overflow allocation). Enough to prove the calling layer, cache, parser,
and metrics end-to-end and to exercise pairwise accuracy. NOT for real results.
"""

from __future__ import annotations

from .schema import Sample

_PAIRS: list[dict] = [
    {
        "pair_id": "bof-strcpy",
        "cwe": "CWE-120",
        "vulnerable": (
            "void handle(char *user){\n"
            "    char buf[16];\n"
            "    strcpy(buf, user);   /* no bounds check */\n"
            "    printf(\"%s\\n\", buf);\n"
            "}"
        ),
        "patched": (
            "void handle(char *user){\n"
            "    char buf[16];\n"
            "    strncpy(buf, user, sizeof(buf) - 1);\n"
            "    buf[sizeof(buf) - 1] = '\\0';\n"
            "    printf(\"%s\\n\", buf);\n"
            "}"
        ),
    },
    {
        "pair_id": "fmt-string",
        "cwe": "CWE-134",
        "vulnerable": (
            "void logmsg(char *msg){\n"
            "    printf(msg);   /* user-controlled format string */\n"
            "}"
        ),
        "patched": (
            "void logmsg(char *msg){\n"
            "    printf(\"%s\", msg);\n"
            "}"
        ),
    },
    {
        "pair_id": "int-overflow-alloc",
        "cwe": "CWE-190",
        "vulnerable": (
            "char *make(size_t n){\n"
            "    char *p = malloc(n * 8);   /* n*8 can overflow */\n"
            "    return p;\n"
            "}"
        ),
        "patched": (
            "char *make(size_t n){\n"
            "    if (n > SIZE_MAX / 8) return NULL;\n"
            "    char *p = malloc(n * 8);\n"
            "    return p;\n"
            "}"
        ),
    },
]


def smoke_samples() -> list[Sample]:
    out: list[Sample] = []
    for pair in _PAIRS:
        out.append(
            Sample(
                id=f"{pair['pair_id']}-vuln",
                code=pair["vulnerable"],
                label=1,
                cwe=pair["cwe"],
                lang="c",
                pair_id=pair["pair_id"],
                variant="vulnerable",
                source="smoke",
            )
        )
        out.append(
            Sample(
                id=f"{pair['pair_id']}-patched",
                code=pair["patched"],
                label=0,
                cwe=pair["cwe"],
                lang="c",
                pair_id=pair["pair_id"],
                variant="patched",
                source="smoke",
            )
        )
    return out
