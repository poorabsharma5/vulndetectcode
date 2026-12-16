"""Live run dashboard: a tiny stdlib HTTP server showing run progress.

`run --dashboard` spins this up in a daemon thread. The runner's listener pushes
each result into a thread-safe :class:`DashboardState`; the browser polls
``/status`` every ~1.5s and renders progress, counts, throughput, ETA, and a
scrolling feed of recent verdicts. No external deps — pure http.server.
"""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


class DashboardState:
    def __init__(self, total: int, model: str, dataset: str):
        self._lock = threading.Lock()
        self.total = total
        self.model = model
        self.dataset = dataset
        self.start = time.time()
        self.done = 0
        self.pred_vuln = 0
        self.pred_safe = 0
        self.unparsed = 0
        self.skipped = 0
        self.cache_hits = 0
        self.correct = 0
        self.finished = False
        self.recent: deque[dict[str, Any]] = deque(maxlen=30)

    def update(self, result, done: int, total: int) -> None:
        with self._lock:
            self.done += 1
            self.total = total
            if result.skipped:
                self.skipped += 1
            elif result.pred is None:
                self.unparsed += 1
            elif result.pred == 1:
                self.pred_vuln += 1
            else:
                self.pred_safe += 1
            if result.cached:
                self.cache_hits += 1
            if result.correct is True:
                self.correct += 1
            self.recent.appendleft({
                "id": result.sample_id,
                "label": result.label,
                "pred": result.pred,
                "p": result.p_vuln,
                "correct": result.correct,
                "cached": result.cached,
                "skipped": result.skipped,
            })

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            elapsed = time.time() - self.start
            rate = self.done / elapsed if elapsed > 0 else 0.0
            remaining = max(self.total - self.done, 0)
            eta = remaining / rate if rate > 0 else None
            graded = self.pred_vuln + self.pred_safe + self.unparsed
            acc = (self.correct / graded) if graded else None
            return {
                "model": self.model,
                "dataset": self.dataset,
                "done": self.done,
                "total": self.total,
                "pct": (100.0 * self.done / self.total) if self.total else 0.0,
                "elapsed_s": round(elapsed, 1),
                "rate_per_min": round(rate * 60, 1),
                "eta_s": round(eta, 0) if eta is not None else None,
                "pred_vuln": self.pred_vuln,
                "pred_safe": self.pred_safe,
                "unparsed": self.unparsed,
                "skipped": self.skipped,
                "cache_hits": self.cache_hits,
                "running_acc": round(acc, 3) if acc is not None else None,
                "finished": self.finished,
                "recent": list(self.recent),
            }


_HTML = """<!doctype html><html><head><meta charset=utf-8>
<title>vulndetect run</title>
<style>
 body{font:14px/1.5 -apple-system,Segoe UI,Roboto,sans-serif;margin:0;background:#0f1419;color:#e6e6e6}
 header{padding:16px 24px;background:#1a2029;border-bottom:1px solid #2a3441}
 h1{margin:0;font-size:18px;color:#7cc4ff} .sub{color:#8a94a0;font-size:13px;margin-top:2px}
 .wrap{padding:20px 24px;max-width:1000px}
 .bar{height:22px;background:#232b36;border-radius:11px;overflow:hidden;margin:14px 0}
 .fill{height:100%;background:linear-gradient(90deg,#2e7dd4,#4fb3ff);width:0;transition:width .4s;text-align:right;color:#fff;font-size:12px;line-height:22px;padding-right:8px}
 .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(120px,1fr));gap:12px;margin:16px 0}
 .card{background:#1a2029;border:1px solid #2a3441;border-radius:8px;padding:12px}
 .card .n{font-size:24px;font-weight:600} .card .l{color:#8a94a0;font-size:12px;text-transform:uppercase;letter-spacing:.5px}
 table{width:100%;border-collapse:collapse;margin-top:8px} th,td{text-align:left;padding:6px 10px;border-bottom:1px solid #232b36;font-size:13px}
 th{color:#8a94a0;font-weight:500} .ok{color:#4ade80} .bad{color:#f87171} .mut{color:#8a94a0}
 .tag{display:inline-block;padding:1px 7px;border-radius:4px;font-size:12px}
 .tv{background:#7f1d1d;color:#fecaca} .ts{background:#14532d;color:#bbf7d0} .tu{background:#3f3f46;color:#d4d4d8}
 .done{color:#4ade80}
</style></head><body>
<header><h1>vulndetect &mdash; live run</h1><div class=sub id=meta></div></header>
<div class=wrap>
 <div class=bar><div class=fill id=fill>0%</div></div>
 <div class=grid id=cards></div>
 <h3 style=margin-bottom:4px>Recent verdicts</h3>
 <table><thead><tr><th>sample</th><th>truth</th><th>predicted</th><th>conf</th><th></th></tr></thead>
 <tbody id=feed></tbody></table>
</div>
<script>
function tag(p,sk){if(sk)return '<span class="tag tu">skip</span>';
 if(p===1)return '<span class="tag tv">VULN</span>';if(p===0)return '<span class="tag ts">safe</span>';
 return '<span class="tag tu">?</span>';}
function fmtEta(s){if(s==null)return '—';s=Math.round(s);let m=Math.floor(s/60),h=Math.floor(m/60);
 if(h)return h+'h '+(m%60)+'m';if(m)return m+'m '+(s%60)+'s';return s+'s';}
async function tick(){
 let r;try{r=await (await fetch('/status')).json()}catch(e){return}
 document.getElementById('meta').textContent=r.model+'  •  '+r.dataset+(r.finished?'  •  COMPLETE':'');
 let f=document.getElementById('fill');f.style.width=r.pct.toFixed(1)+'%';f.textContent=r.pct.toFixed(0)+'%';
 if(r.finished)f.style.background='#16a34a';
 let cards=[['done',r.done+' / '+r.total],['pred VULN',r.pred_vuln],['pred safe',r.pred_safe],
  ['unparsed',r.unparsed],['skipped',r.skipped],['cache hits',r.cache_hits],
  ['running acc',r.running_acc==null?'—':(r.running_acc*100).toFixed(1)+'%'],
  ['rate',r.rate_per_min+'/min'],['ETA',fmtEta(r.eta_s)],['elapsed',fmtEta(r.elapsed_s)]];
 document.getElementById('cards').innerHTML=cards.map(c=>
  '<div class=card><div class=n>'+c[1]+'</div><div class=l>'+c[0]+'</div></div>').join('');
 document.getElementById('feed').innerHTML=r.recent.map(x=>{
  let mk=x.correct===true?'<span class=ok>✓</span>':(x.correct===false?'<span class=bad>✗</span>':'<span class=mut>·</span>');
  let cc=x.cached?' <span class=mut>(cached)</span>':'';
  return '<tr><td class=mut>'+x.id+'</td><td>'+(x.label===1?'VULN':'safe')+'</td><td>'+tag(x.pred,x.skipped)+'</td><td>'+(x.p==null?'—':x.p.toFixed(2))+'</td><td>'+mk+cc+'</td></tr>';
 }).join('');
}
setInterval(tick,1500);tick();
</script></body></html>"""


class _Handler(BaseHTTPRequestHandler):
    state: DashboardState = None  # set by serve()

    def log_message(self, *args):  # silence request logging
        pass

    def do_GET(self):
        if self.path.startswith("/status"):
            body = json.dumps(self.state.snapshot()).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            body = _HTML.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)


def serve(state: DashboardState, port: int = 8765) -> ThreadingHTTPServer:
    """Start the dashboard server in a daemon thread; return the server."""
    handler = type("H", (_Handler,), {"state": state})
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return server
