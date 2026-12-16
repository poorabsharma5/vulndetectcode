"""Post-cutoff CVE harvester.

Builds the "unseen" evaluation set for the contamination audit (study C) and the
temporal-shift analysis (study A): vulnerabilities disclosed AFTER every evaluated
model's release, so genuine reasoning can be separated from memorized-CVE recall.

Pipeline:
  1. NVD 2.0 API: CVEs published in [since, until], in 120-day windows (API limit),
     keeping those with a CWE from ``cwe_filter`` and a GitHub fixing-commit reference.
  2. GitHub (via the ``gh`` CLI, so the user's token applies): keep repos whose
     primary language is C/C++, then fetch each fixing commit's changed files.
  3. Fetch each changed C/C++ file before (parent commit) and after (fixing commit),
     parse with tree-sitter, and find the function definitions touched by the diff.
  4. Keep commits that change exactly ONE function (PrimeVul-style strict labelling):
     pre-fix body = vulnerable, post-fix body = patched -> paired Samples.

Every network response is cached under ``data/raw/postcutoff/`` so a run can be
interrupted and resumed without re-downloading. Labels still need a manual check
of a random sample (threat-to-validity mitigation).

Requires the optional deps: ``uv pip install -e '.[harvest]'``.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Callable, Iterator

from .schema import Sample

NVD_API = "https://services.nvd.nist.gov/rest/json/cves/2.0"
NVD_SLEEP = 6.5  # public rate limit: 5 requests / 30 s without an API key
WINDOW_DAYS = 120  # NVD maximum pubStartDate..pubEndDate range

COMMIT_RE = re.compile(r"https?://github\.com/([\w.-]+)/([\w.-]+)/commit/([0-9a-f]{7,40})", re.I)
C_EXT = {".c": "c", ".h": "c"}
CPP_EXT = {".cc": "cpp", ".cpp": "cpp", ".cxx": "cpp", ".hpp": "cpp", ".hh": "cpp", ".hxx": "cpp"}
CODE_LANGS = {"C", "C++"}
HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", re.M)
SKIP_CWES = {"NVD-CWE-Other", "NVD-CWE-noinfo"}


@dataclass
class Candidate:
    cve: str
    published: str
    cwes: list[str]
    description: str
    owner: str
    repo: str
    sha: str


# ------------------------------------------------------------------ caching helpers
def _cache_json(path: Path, fetch: Callable[[], object]) -> object:
    if path.exists():
        return json.loads(path.read_text())
    data = fetch()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return data


def _gh_api(endpoint: str) -> object:
    """Call the GitHub REST API through the authenticated ``gh`` CLI."""
    for attempt in range(3):
        proc = subprocess.run(["gh", "api", endpoint], capture_output=True, text=True)
        if proc.returncode == 0:
            return json.loads(proc.stdout)
        if "Not Found" in proc.stderr or "HTTP 404" in proc.stderr or "HTTP 422" in proc.stderr:
            return None
        if "rate limit" in proc.stderr.lower():
            time.sleep(60)
        else:
            time.sleep(2 * (attempt + 1))
    return None


def _get(url: str, timeout: float = 60.0) -> bytes | None:
    import requests

    for attempt in range(3):
        try:
            r = requests.get(url, timeout=timeout)
            if r.status_code == 200:
                return r.content
            if r.status_code == 404:
                return None
        except requests.RequestException:
            pass
        time.sleep(2 * (attempt + 1))
    return None


# ------------------------------------------------------------------ step 1: NVD
def _windows(since: date, until: date) -> Iterator[tuple[date, date]]:
    start = since
    while start < until:
        end = min(start + timedelta(days=WINDOW_DAYS), until)
        yield start, end
        start = end


def nvd_candidates(since: date, until: date, cwe_filter: set[str] | None, cache_dir: Path,
                   log: Callable[[str], None] = print) -> list[Candidate]:
    """CVEs published in [since, until] with an allowed CWE and a GitHub commit reference."""
    import requests

    out: list[Candidate] = []
    for w0, w1 in _windows(since, until):
        idx = 0
        while True:
            page = cache_dir / "nvd" / f"{w0}_{w1}_{idx}.json"

            def fetch():
                params = {"pubStartDate": f"{w0}T00:00:00.000", "pubEndDate": f"{w1}T00:00:00.000",
                          "resultsPerPage": 2000, "startIndex": idx}
                status = "no response"
                for attempt in range(8):
                    try:
                        r = requests.get(NVD_API, params=params, timeout=180)
                        status = r.status_code
                        if r.status_code == 200:
                            time.sleep(NVD_SLEEP)
                            return r.json()
                    except requests.RequestException as e:  # NVD is slow; timeouts are common
                        status = type(e).__name__
                    log(f"NVD retry {attempt + 1}/8 ({status})")
                    time.sleep(NVD_SLEEP + 15 * (attempt + 1))
                raise RuntimeError(f"NVD request failed: {status}")

            data = _cache_json(page, fetch)
            for item in data["vulnerabilities"]:
                cve = item["cve"]
                cwes = sorted({d["value"] for w in cve.get("weaknesses", []) for d in w["description"]} - SKIP_CWES)
                if cwe_filter is not None and not (set(cwes) & cwe_filter):
                    continue
                desc = next((d["value"] for d in cve.get("descriptions", []) if d["lang"] == "en"), "")
                seen = set()
                for ref in cve.get("references", []):
                    m = COMMIT_RE.match(ref["url"])
                    if m and m.group(3).lower() not in seen:
                        seen.add(m.group(3).lower())
                        out.append(Candidate(cve["id"], cve["published"], cwes, desc,
                                             m.group(1), m.group(2).removesuffix(".git"), m.group(3).lower()))
            idx += data["resultsPerPage"]
            log(f"NVD {w0}..{w1}: {min(idx, data['totalResults'])}/{data['totalResults']} scanned, {len(out)} candidates")
            if idx >= data["totalResults"] or data["resultsPerPage"] == 0:
                break
    return out


# ------------------------------------------------------------------ step 3: function extraction
def _parser(lang: str):
    from tree_sitter import Language, Parser

    if lang == "c":
        import tree_sitter_c as ts
    else:
        import tree_sitter_cpp as ts
    return Parser(Language(ts.language()))


def _func_name(node) -> str | None:
    decl = node.child_by_field_name("declarator")
    while decl is not None:
        if decl.type in ("identifier", "field_identifier", "qualified_identifier", "operator_name", "destructor_name"):
            return decl.text.decode("utf-8", "replace")
        nxt = decl.child_by_field_name("declarator")
        if nxt is None:
            ids = [c for c in decl.children if c.type in ("identifier", "field_identifier", "qualified_identifier")]
            return ids[0].text.decode("utf-8", "replace") if ids else None
        decl = nxt
    return None


def functions(source: bytes, lang: str) -> list[tuple[str, int, int, str]]:
    """(name, start_line, end_line, text) for every function definition (1-based lines)."""
    tree = _parser(lang).parse(source)
    out = []
    stack = [tree.root_node]
    while stack:
        n = stack.pop()
        if n.type == "function_definition":
            name = _func_name(n)
            if name:
                out.append((name, n.start_point[0] + 1, n.end_point[0] + 1,
                            source[n.start_byte:n.end_byte].decode("utf-8", "replace")))
            continue
        stack.extend(n.children)
    return out


def changed_lines(patch: str) -> tuple[set[int], set[int]]:
    """Old-file and new-file line numbers touched by a unified-diff patch."""
    old, new = set(), set()
    for hunk in re.split(r"(?=^@@ )", patch, flags=re.M):
        m = HUNK_RE.match(hunk)
        if not m:
            continue
        o, nn = int(m.group(1)), int(m.group(3))
        for line in hunk.splitlines()[1:]:
            if line.startswith("-"):
                old.add(o); o += 1
            elif line.startswith("+"):
                new.add(nn); nn += 1
            elif line.startswith("\\"):
                continue
            else:
                o += 1; nn += 1
    return old, new


def _norm(code: str) -> str:
    return re.sub(r"\s+", "", code)


def extract_changed_functions(pre: bytes, post: bytes, patch: str, lang: str) -> list[tuple[str, str, str]]:
    """(name, pre_func, post_func) for functions whose body changed (whitespace-insensitive)."""
    old_l, new_l = changed_lines(patch)
    pre_f = {name: (a, b, t) for name, a, b, t in functions(pre, lang)}
    post_f = {name: (a, b, t) for name, a, b, t in functions(post, lang)}
    touched = {n for n, (a, b, _) in pre_f.items() if any(a <= x <= b for x in old_l)}
    touched |= {n for n, (a, b, _) in post_f.items() if any(a <= x <= b for x in new_l)}
    out = []
    for name in sorted(touched):
        if name in pre_f and name in post_f and _norm(pre_f[name][2]) != _norm(post_f[name][2]):
            out.append((name, pre_f[name][2], post_f[name][2]))
    return out


# ------------------------------------------------------------------ step 2 + 4: GitHub -> Samples
def _lang_of(path: str) -> str | None:
    ext = Path(path).suffix.lower()
    return C_EXT.get(ext) or CPP_EXT.get(ext)


def _primary_cwe(cwes: list[str], cwe_filter: set[str] | None) -> str | None:
    for c in cwes:
        if cwe_filter is None or c in cwe_filter:
            return c
    return cwes[0] if cwes else None


def harvest_postcutoff(
    since: date,
    until: date | None = None,
    cwe_filter: set[str] | None = None,
    cache_dir: Path | str = Path("data/raw/postcutoff"),
    max_code_files: int = 3,
    log: Callable[[str], None] = print,
) -> tuple[list[Sample], dict[str, int]]:
    """Harvest post-cutoff CVEs into paired Samples. Returns (samples, funnel counts)."""
    cache_dir = Path(cache_dir)
    until = until or date.today()
    funnel: dict[str, int] = {}
    cands = nvd_candidates(since, until, cwe_filter, cache_dir, log)
    funnel["nvd_cve_commit_refs"] = len(cands)

    # Repo language filter (one cached call per repo).
    langs: dict[str, str | None] = {}
    for c in cands:
        key = f"{c.owner}/{c.repo}".lower()
        if key not in langs:
            info = _cache_json(cache_dir / "gh_repos" / (key.replace("/", "__") + ".json"),
                               lambda: _gh_api(f"repos/{c.owner}/{c.repo}") or {})
            langs[key] = info.get("language") if isinstance(info, dict) else None
    cands = [c for c in cands if langs.get(f"{c.owner}/{c.repo}".lower()) in CODE_LANGS]
    funnel["c_cpp_repo"] = len(cands)
    log(f"{len(cands)} candidates in C/C++ repositories ({len(langs)} repos checked)")

    samples: list[Sample] = []
    seen_hash: set[str] = set()
    n_commit_ok = n_single = 0
    for i, c in enumerate(cands):
        commit = _cache_json(cache_dir / "gh_commits" / f"{c.owner}__{c.repo}__{c.sha}.json".lower(),
                             lambda: _gh_api(f"repos/{c.owner}/{c.repo}/commits/{c.sha}") or {})
        if not commit or not commit.get("parents"):
            continue
        files = [f for f in commit.get("files", []) if _lang_of(f["filename"]) and f.get("patch")
                 and f.get("status") == "modified"]
        if not files or len(files) > max_code_files:
            continue
        n_commit_ok += 1
        full_sha, parent = commit["sha"], commit["parents"][0]["sha"]
        changed: list[tuple[str, str, str, str, str]] = []
        for f in files:
            lang = _lang_of(f["filename"])
            base = f"https://raw.githubusercontent.com/{c.owner}/{c.repo}"
            raw_dir = cache_dir / "gh_raw" / f"{c.owner}__{c.repo}".lower()
            pre = _cached_bytes(raw_dir / f"{parent}__{_safe(f['filename'])}", f"{base}/{parent}/{f['filename']}")
            post = _cached_bytes(raw_dir / f"{full_sha}__{_safe(f['filename'])}", f"{base}/{full_sha}/{f['filename']}")
            if pre is None or post is None:
                continue
            for name, a, b in extract_changed_functions(pre, post, f["patch"], lang):
                changed.append((f["filename"], lang, name, a, b))
        if len(changed) != 1:  # strict: exactly one changed function in the whole commit
            continue
        n_single += 1
        fname, lang, func, vuln, patched = changed[0]
        h = hashlib.sha256(_norm(vuln).encode()).hexdigest()
        if h in seen_hash:
            continue
        seen_hash.add(h)
        pair_id = f"{c.cve}:{full_sha[:12]}"
        meta = {"cve": c.cve, "published": c.published, "cwes": c.cwes, "repo": f"{c.owner}/{c.repo}",
                "commit": full_sha, "file": fname, "function": func, "description": c.description[:500]}
        cwe = _primary_cwe(c.cwes, cwe_filter)
        for variant, code, label in (("vulnerable", vuln, 1), ("patched", patched, 0)):
            samples.append(Sample(id=f"{pair_id}:{variant}", code=code, label=label, cwe=cwe, lang=lang,
                                  project=f"{c.owner}/{c.repo}", pair_id=pair_id, variant=variant,
                                  source="cve_postcutoff", meta=meta))
        if (i + 1) % 50 == 0:
            log(f"commits {i + 1}/{len(cands)}: {n_single} single-function pairs")
    funnel["commit_with_1_3_code_files"] = n_commit_ok
    funnel["single_function_pairs"] = n_single
    funnel["pairs_after_dedup"] = len(samples) // 2
    return samples, funnel


def _safe(path: str) -> str:
    return path.replace("/", "__")


def _cached_bytes(path: Path, url: str) -> bytes | None:
    if path.exists():
        data = path.read_bytes()
        return None if data == b"\x00MISSING" else data
    data = _get(url)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data if data is not None else b"\x00MISSING")
    return data


def parse_date(s: str) -> date:
    return datetime.strptime(s, "%Y-%m-%d").date()
