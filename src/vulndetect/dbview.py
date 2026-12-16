"""Browser DB viewer for the project's SQLite + run results (stdlib only).

`vulndetect db` builds a single read-only browse database that gathers:
  - cache_responses : the raw model-response cache (data/cache.sqlite)
  - results_<name>  : every run's per-sample results (data/results/*.jsonl),
                      including detection runs and Study-A records
and serves a small web UI: a table list, row viewer, and a read-only SQL box.
Aggregate metrics (accuracy/F1/ECE/coverage) are derived from these per-sample
tables — or read straight from studyA_*_metrics.json.

No external dependencies; safe for offline use.
"""

from __future__ import annotations

import json
import sqlite3
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse


def _import_jsonl(conn: sqlite3.Connection, table: str, path: Path) -> int:
    rows = []
    keys: list[str] = []
    seen: set[str] = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            for kk in obj:
                if kk not in seen:
                    seen.add(kk)
                    keys.append(kk)
            rows.append(obj)
    if not keys:
        return 0
    cols = ", ".join(f'"{k}" TEXT' for k in keys)
    conn.execute(f'CREATE TABLE "{table}" ({cols})')
    ph = ", ".join("?" for _ in keys)
    for obj in rows:
        vals = []
        for k in keys:
            v = obj.get(k)
            vals.append(json.dumps(v) if isinstance(v, (dict, list)) else v)
        conn.execute(f'INSERT INTO "{table}" VALUES ({ph})', vals)
    return len(rows)


def build_browse_db(dest: Path, cache_path: Path, results_dir: Path) -> Path:
    """(Re)build the combined browse database. Returns its path."""
    if dest.exists():
        dest.unlink()
    conn = sqlite3.connect(dest)
    # Cache responses (small) copied in verbatim.
    if cache_path.exists():
        src = sqlite3.connect(f"file:{cache_path}?mode=ro", uri=True)
        cols = [r[1] for r in src.execute("PRAGMA table_info(responses)")]
        if cols:
            collist = ", ".join(f'"{c}"' for c in cols)
            conn.execute(f'CREATE TABLE cache_responses ({", ".join(c+" TEXT" for c in cols)})')
            ph = ", ".join("?" for _ in cols)
            for row in src.execute(f"SELECT {collist} FROM responses"):
                conn.execute(f"INSERT INTO cache_responses VALUES ({ph})", row)
        src.close()
    # Every results JSONL as its own table.
    for p in sorted(results_dir.glob("*.jsonl")):
        table = "results_" + p.stem.replace("-", "_").replace(".", "_")
        try:
            _import_jsonl(conn, table, p)
        except Exception:
            pass
    conn.commit()
    conn.close()
    return dest


_STYLE = """
body{font:14px -apple-system,Segoe UI,Roboto,sans-serif;margin:0;background:#0f1419;color:#e6e6e6}
header{padding:12px 20px;background:#1a2029;border-bottom:1px solid #2a3441}
h1{margin:0;font-size:16px;color:#7cc4ff}
.layout{display:flex;min-height:calc(100vh - 50px)}
nav{width:230px;background:#151b23;border-right:1px solid #2a3441;padding:12px;overflow:auto}
nav a{display:block;padding:5px 8px;color:#b8c2cc;text-decoration:none;border-radius:5px;font-size:13px}
nav a:hover{background:#232b36}
main{flex:1;padding:16px 20px;overflow:auto}
form{margin-bottom:14px}
textarea{width:100%;height:60px;background:#0d1117;color:#e6e6e6;border:1px solid #2a3441;border-radius:6px;padding:8px;font:13px Consolas,monospace}
button{background:#2e7dd4;color:#fff;border:0;border-radius:6px;padding:7px 16px;cursor:pointer;margin-top:6px}
table{border-collapse:collapse;width:100%;font-size:12px}
th,td{border:1px solid #232b36;padding:4px 8px;text-align:left;max-width:520px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
th{background:#1f3864;color:#fff;position:sticky;top:0}
tr:nth-child(even){background:#161c24}
.err{color:#f87171;padding:8px;background:#2a1215;border-radius:6px}
.muted{color:#8a94a0;font-size:12px}
"""


class _Handler(BaseHTTPRequestHandler):
    db_path: str = ""

    def log_message(self, *a):
        pass

    def _conn(self):
        return sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)

    def do_GET(self):
        u = urlparse(self.path)
        qs = parse_qs(u.query)
        conn = self._conn()
        tables = [r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]

        table = qs.get("table", [tables[0] if tables else ""])[0]
        sql = qs.get("q", [""])[0]
        error = None
        cols: list[str] = []
        rows: list = []

        if sql.strip():
            low = sql.strip().lower()
            if not (low.startswith("select") or low.startswith("with") or low.startswith("pragma")):
                error = "Only SELECT / WITH / PRAGMA queries allowed (read-only)."
            else:
                try:
                    cur = conn.execute(sql)
                    cols = [d[0] for d in cur.description]
                    rows = cur.fetchmany(500)
                except Exception as e:
                    error = str(e)
        elif table:
            try:
                cur = conn.execute(f'SELECT * FROM "{table}" LIMIT 300')
                cols = [d[0] for d in cur.description]
                rows = cur.fetchall()
            except Exception as e:
                error = str(e)
        conn.close()

        nav = "".join(f'<a href="/?table={escape(t)}">{escape(t)}</a>' for t in tables)
        thead = "".join(f"<th>{escape(str(c))}</th>" for c in cols)
        tbody = ""
        for r in rows:
            tbody += "<tr>" + "".join(
                f"<td>{escape(str(v)[:400]) if v is not None else ''}</td>" for v in r) + "</tr>"
        err_html = f'<div class=err>{escape(error)}</div>' if error else ""
        body = f"""<!doctype html><html><head><meta charset=utf-8><title>vulndetect db</title>
<style>{_STYLE}</style></head><body>
<header><h1>vulndetect &mdash; database browser <span class=muted>(read-only)</span></h1></header>
<div class=layout>
<nav><div class=muted>TABLES</div>{nav}</nav>
<main>
<form method=get>
<textarea name=q placeholder="SELECT * FROM {escape(table)} LIMIT 50">{escape(sql)}</textarea>
<button type=submit>Run SQL</button>
<span class=muted>&nbsp; viewing: <b>{escape(table)}</b> &middot; {len(rows)} rows shown</span>
</form>
{err_html}
<table><thead><tr>{thead}</tr></thead><tbody>{tbody}</tbody></table>
</main></div></body></html>"""
        data = body.encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def serve(db_path: Path, port: int = 8770) -> ThreadingHTTPServer:
    handler = type("H", (_Handler,), {"db_path": str(db_path)})
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    import threading
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server
