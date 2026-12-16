"""vulndetect CLI: fetch-data | smoke | run | report | models | cache-stats."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from .config import enabled_models, get_settings, load_roster
from .data.schema import Sample, load_jsonl
from .data.smoke import smoke_samples
from .detect.runner import DetectionResult, run_detection
from .eval.metrics import compute_metrics

app = typer.Typer(help="LLM vulnerability-detection research harness.", no_args_is_help=True)
console = Console()


def _default_model_names() -> list[str]:
    return [m.name for m in enabled_models()]


def _save_results(results: list[DetectionResult], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r.__dict__, ensure_ascii=False) + "\n")


def _load_results(path: Path) -> list[DetectionResult]:
    out: list[DetectionResult] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(DetectionResult(**json.loads(line)))
    return out


def _print_metrics_table(results: list[DetectionResult]) -> None:
    models = sorted({r.model for r in results})
    table = Table(title="Detection metrics", show_lines=False)
    for col in ("model", "n", "cov", "P", "R", "F1", "FPR", "acc", "VD-S", "pair-acc"):
        table.add_column(col)
    for m in models:
        mt = compute_metrics(results, m)
        table.add_row(
            m,
            str(mt.n),
            f"{mt.coverage:.2f}",
            f"{mt.precision:.2f}",
            f"{mt.recall:.2f}",
            f"{mt.f1:.2f}",
            f"{mt.fpr:.2f}",
            f"{mt.accuracy:.2f}",
            "-" if mt.vd_s is None else f"{mt.vd_s:.2f}",
            "-" if mt.pairwise_acc is None else f"{mt.pairwise_acc:.2f} (n={mt.n_pairs})",
        )
    console.print(table)


def _print_verdict_table(results: list[DetectionResult]) -> None:
    """Per-sample verdict comparison across models (the 'test the output' view)."""
    models = sorted({r.model for r in results})
    sample_ids = sorted({r.sample_id for r in results})
    lut = {(r.model, r.sample_id): r for r in results}

    table = Table(title="Per-sample verdicts", show_lines=True)
    table.add_column("sample")
    table.add_column("label")
    for m in models:
        table.add_column(m)
    for sid in sample_ids:
        any_r = next(r for r in results if r.sample_id == sid)
        row = [sid, "VULN" if any_r.label == 1 else "safe"]
        for m in models:
            r = lut.get((m, sid))
            if r is None:
                row.append("-")
                continue
            pred = {1: "VULN", 0: "safe", None: "?"}[r.pred]
            conf = "" if r.p_vuln is None else f" {r.p_vuln:.2f}"
            mark = "" if r.correct is None else ("✓" if r.correct else "✗")
            cache = "·" if r.cached else ""
            row.append(f"{mark}{cache} {pred}{conf}".strip())
        table.add_row(*row)
    console.print(table)


def _make_progress():
    def cb(model: str, i: int, n: int):
        console.print(f"  [{model}] {i}/{n}", end="\r")
    return cb


@app.command()
def models() -> None:
    """List the model roster."""
    table = Table(title="Roster (models.toml)")
    for col in ("name", "backend", "model", "base_url", "logprobs", "enabled"):
        table.add_column(col)
    for m in load_roster():
        table.add_row(
            m.name, m.backend, m.model, m.base_url or "-",
            "yes" if m.has_logprobs else "no",
            "✓" if m.enabled else "·",
        )
    console.print(table)


@app.command()
def smoke(
    few_shot: int = typer.Option(0, help="few-shot examples (0/3/5)"),
    model: list[str] = typer.Option(None, "--model", "-m", help="override roster models"),
    no_cache: bool = typer.Option(False, help="bypass the response cache"),
) -> None:
    """Run detection on the embedded C samples across models and print outputs."""
    names = model or _default_model_names()
    if not names:
        console.print("[red]No enabled models. Edit models.toml.[/red]")
        raise typer.Exit(1)
    samples = smoke_samples()
    console.print(f"Running {len(samples)} smoke samples x {len(names)} model(s): {', '.join(names)}")
    results = run_detection(
        samples, names, few_shot=few_shot, use_cache=not no_cache, progress=_make_progress()
    )
    console.print()
    _print_verdict_table(results)
    _print_metrics_table(results)


def _balanced_sample(samples: list[Sample], n: int) -> list[Sample]:
    """Take up to n samples, split evenly between vulnerable and safe classes."""
    pos = [s for s in samples if s.label == 1]
    neg = [s for s in samples if s.label == 0]
    half = n // 2
    take_pos = pos[: min(half, len(pos))]
    take_neg = neg[: n - len(take_pos)]
    out = take_pos + take_neg
    out.sort(key=lambda s: s.id)  # interleave-ish stable order
    return out


@app.command()
def run(
    dataset: Path = typer.Argument(..., help="JSONL of Sample records (processed dir)"),
    sample: Optional[int] = typer.Option(None, help="cap number of samples"),
    balanced: bool = typer.Option(False, help="even split of vulnerable/safe (needs --sample)"),
    few_shot: int = typer.Option(0, help="few-shot examples (0/3/5)"),
    model: list[str] = typer.Option(None, "--model", "-m"),
    out: Optional[Path] = typer.Option(None, help="results JSONL output path"),
    no_cache: bool = typer.Option(False, help="bypass the response cache"),
    max_input_tokens: int = typer.Option(6000, help="skip prompts estimated larger than this"),
    dashboard: bool = typer.Option(False, help="serve a live web dashboard"),
    port: int = typer.Option(8765, help="dashboard port"),
) -> None:
    """Run detection on a dataset JSONL and save results for `report`."""
    names = model or _default_model_names()
    samples = load_jsonl(dataset)
    if balanced and sample is not None:
        samples = _balanced_sample(samples, sample)
    elif sample is not None:
        samples = samples[:sample]

    n_pos = sum(s.label for s in samples)
    console.print(
        f"Running {len(samples)} samples (vuln={n_pos}, safe={len(samples) - n_pos}) "
        f"x {len(names)} model(s): {', '.join(names)}"
    )

    state = server = listener = None
    if dashboard:
        from .dashboard import DashboardState, serve

        state = DashboardState(total=len(samples) * len(names), model=", ".join(names),
                               dataset=dataset.name)
        server = serve(state, port=port)
        listener = state.update
        console.print(f"[green]Dashboard live -> http://localhost:{port}[/green]")

    results = run_detection(
        samples, names, few_shot=few_shot, use_cache=not no_cache,
        max_input_tokens=max_input_tokens, progress=_make_progress(), listener=listener,
    )
    settings = get_settings()
    out = out or (settings.results_dir / f"{dataset.stem}_fs{few_shot}.jsonl")
    _save_results(results, out)
    console.print(f"\nSaved {len(results)} results -> {out}")
    _print_metrics_table(results)

    if dashboard and state is not None:
        state.finished = True
        console.print(f"[green]Run complete. Dashboard still live at "
                      f"http://localhost:{port} — Ctrl-C to exit.[/green]")
        try:
            import time
            while True:
                time.sleep(3600)
        except KeyboardInterrupt:
            server.shutdown()


@app.command()
def report(results: Path = typer.Argument(..., help="results JSONL from `run`")) -> None:
    """Print metrics for a saved results file."""
    res = _load_results(results)
    _print_verdict_table(res) if len(res) <= 60 else None
    _print_metrics_table(res)


@app.command()
def show(
    results: Optional[Path] = typer.Argument(None, help="results JSONL (default: newest in results dir)"),
    only: Optional[str] = typer.Option(None, help="filter: wrong | skipped | correct"),
    full: bool = typer.Option(False, help="print the model's full reply text"),
    csv: Optional[Path] = typer.Option(None, help="also export rows to this CSV path"),
) -> None:
    """Browse a run's output as a readable table (and optionally export CSV)."""
    settings = get_settings()
    if results is None:
        files = sorted(settings.results_dir.glob("*.jsonl"), key=lambda p: p.stat().st_mtime)
        if not files:
            console.print("[red]No results files found.[/red]")
            raise typer.Exit(1)
        results = files[-1]
        console.print(f"[dim]newest: {results}[/dim]")

    rows = _load_results(results)

    def keep(r: DetectionResult) -> bool:
        if only == "wrong":
            return r.correct is False
        if only == "skipped":
            return r.skipped
        if only == "correct":
            return r.correct is True
        return True

    rows = [r for r in rows if keep(r)]

    table = Table(title=f"{results.name}  ({len(rows)} rows)", show_lines=full)
    for col in ("sample", "truth", "pred", "conf", "✓", "reply"):
        table.add_column(col)
    for r in rows:
        mark = "·" if r.correct is None else ("[green]✓[/green]" if r.correct else "[red]✗[/red]")
        reply = r.text if full else r.text.replace("\n", " ")[:50]
        table.add_row(
            r.sample_id.replace("primevul-test-", ""),
            "VULN" if r.label == 1 else "safe",
            {1: "VULN", 0: "safe", None: "—"}[r.pred],
            "—" if r.p_vuln is None else f"{r.p_vuln:.2f}",
            mark,
            reply,
        )
    console.print(table)

    if csv is not None:
        import csv as _csv

        with open(csv, "w", newline="") as f:
            w = _csv.writer(f)
            w.writerow(["sample_id", "label", "pred", "p_vuln", "correct", "skipped", "text"])
            for r in rows:
                w.writerow([r.sample_id, r.label, r.pred, r.p_vuln, r.correct, r.skipped, r.text])
        console.print(f"[green]CSV -> {csv}[/green]")


@app.command(name="study-a")
def study_a(
    calib: Path = typer.Option(Path("data/processed/primevul/valid.jsonl"), help="calibration split"),
    eval_: Path = typer.Option(Path("data/processed/primevul/test_paired.jsonl"), "--eval", help="evaluation split"),
    model: str = typer.Option("pilot-local", "--model", "-m"),
    few_shot: int = typer.Option(3, help="few-shot examples"),
    k: int = typer.Option(5, help="self-consistency samples"),
    sc_temp: float = typer.Option(0.7, help="self-consistency temperature"),
    alpha: float = typer.Option(0.1, help="conformal error budget (target miss rate)"),
    calib_n: int = typer.Option(150, help="cap calibration samples"),
    eval_n: int = typer.Option(200, help="cap eval samples"),
    balanced: bool = typer.Option(True, help="balance calibration classes"),
    max_tokens: int = typer.Option(256, help="completion cap for verbalized + self-consistency calls"),
    dashboard: bool = typer.Option(False, help="serve a live web dashboard"),
    port: int = typer.Option(8765, help="dashboard port"),
) -> None:
    """Study A: elicit 3 confidence signals, calibrate, and run conformal prediction."""
    import json as _json

    from .calibrate.collect import collect_confidence, save_records
    from .calibrate.study import run_study_a

    settings = get_settings()
    calib_samples = load_jsonl(calib)
    eval_samples = load_jsonl(eval_)
    if balanced:
        calib_samples = _balanced_sample(calib_samples, calib_n)
    else:
        calib_samples = calib_samples[:calib_n]
    eval_samples = eval_samples[:eval_n]

    console.print(f"[bold]Study A[/bold]  model={model}  k={k}  alpha={alpha}")
    console.print(f"Collecting confidence: calib={len(calib_samples)} ({calib.name}), "
                  f"eval={len(eval_samples)} ({eval_.name})")
    total = len(calib_samples) + len(eval_samples)
    console.print(f"[dim]~{total*(2+k)} model calls (cached/resumable)[/dim]")

    state = server = listener = None
    if dashboard:
        from .dashboard import DashboardState, serve

        state = DashboardState(total=total, model=model, dataset=f"study-a {calib.name}+{eval_.name}")
        server = serve(state, port=port)
        listener = state.update
        console.print(f"[green]Dashboard live -> http://localhost:{port}[/green]")

    calib_rec = collect_confidence(calib_samples, model, few_shot=few_shot, k=k,
                                   sc_temperature=sc_temp, max_tokens=max_tokens, progress=_make_progress(),
                                   listener=listener, done_offset=0, grand_total=total)
    console.print()
    eval_rec = collect_confidence(eval_samples, model, few_shot=few_shot, k=k,
                                  sc_temperature=sc_temp, max_tokens=max_tokens, progress=_make_progress(),
                                  listener=listener, done_offset=len(calib_samples), grand_total=total)
    console.print()

    save_records(calib_rec, settings.results_dir / f"studyA_{model}_calib.jsonl")
    save_records(eval_rec, settings.results_dir / f"studyA_{model}_eval.jsonl")

    results = run_study_a(calib_rec, eval_rec, alpha=alpha)
    if not results:
        console.print("[red]No signal had enough usable data. Try larger caps or check logprob support.[/red]")
        raise typer.Exit(1)

    # Calibration table
    t1 = Table(title=f"Calibration (eval={eval_.name}, n varies per signal)")
    for c in ("signal", "n", "ECE raw", "ECE cal", "Brier raw", "Brier cal", "AUROC", "temp T"):
        t1.add_column(c)
    for r in results:
        t1.add_row(r.signal, str(r.n_eval), f"{r.ece_raw:.3f}", f"{r.ece_cal:.3f}",
                   f"{r.brier_raw:.3f}", f"{r.brier_cal:.3f}",
                   "-" if r.auroc is None else f"{r.auroc:.3f}", f"{r.temperature:.2f}")
    console.print(t1)

    # Conformal table
    t2 = Table(title=f"Conformal prediction (alpha={alpha}, target coverage>={1-alpha:.2f})")
    for c in ("signal", "cov marg", "size marg", "abstain marg", "cov mond", "size mond", "abstain mond"):
        t2.add_column(c)
    for r in results:
        t2.add_row(r.signal, f"{r.cov_marginal:.2f}", f"{r.size_marginal:.2f}", f"{r.abstain_marginal:.2f}",
                   f"{r.cov_mondrian:.2f}", f"{r.size_mondrian:.2f}", f"{r.abstain_mondrian:.2f}")
    console.print(t2)

    # Persist the computed metrics (not just raw records) as JSON.
    from dataclasses import asdict as _asdict

    metrics_path = settings.results_dir / f"studyA_{model}_metrics.json"
    with open(metrics_path, "w") as f:
        _json.dump({"model": model, "alpha": alpha, "k": k,
                    "signals": [_asdict(r) for r in results]}, f, indent=2)
    console.print(f"[dim]Records: {settings.results_dir}/studyA_{model}_*.jsonl | "
                  f"Metrics: {metrics_path.name}[/dim]")

    if dashboard and state is not None:
        state.finished = True
        console.print(f"[green]Complete. Dashboard live at http://localhost:{port} — Ctrl-C to exit.[/green]")
        try:
            import time
            while True:
                time.sleep(3600)
        except KeyboardInterrupt:
            server.shutdown()


@app.command()
def db(
    port: int = typer.Option(8770, help="port for the DB browser"),
    rebuild: bool = typer.Option(True, help="rebuild the combined browse DB from latest data"),
) -> None:
    """Launch a read-only browser DB viewer (cache + all run results) at localhost:PORT."""
    import time

    from .dbview import build_browse_db, serve

    settings = get_settings()
    settings.ensure_dirs()
    browse = settings.results_dir / "browse.sqlite"
    if rebuild or not browse.exists():
        console.print("[dim]building browse DB from cache + results...[/dim]")
        build_browse_db(browse, settings.cache_db, settings.results_dir)
    serve(browse, port=port)
    console.print(f"[green]DB browser live -> http://localhost:{port}[/green]")
    console.print(f"[dim]source: {browse}  (re-run `vulndetect db` to refresh)  Ctrl-C to exit[/dim]")
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        pass


@app.command(name="cache-stats")
def cache_stats() -> None:
    """Show cache row counts by model."""
    from .cache.store import default_store

    s = default_store().stats()
    console.print(f"Total cached responses: {s['total']}")
    for model, n in sorted(s["by_model"].items()):
        console.print(f"  {model}: {n}")


@app.command(name="fetch-data")
def fetch_data(
    dataset: str = typer.Argument("primevul", help="dataset to fetch: primevul"),
    lang: list[str] = typer.Option(["c", "cpp"], help="languages to keep"),
    limit: Optional[int] = typer.Option(None, help="cap rows (for a quick slice)"),
) -> None:
    """Acquire + normalize a dataset into processed JSONL."""
    if dataset == "primevul":
        from .data.primevul import fetch_primevul

        out = fetch_primevul(languages=set(lang), limit=limit)
    elif dataset == "primevul-paired":
        from .data.primevul import fetch_primevul_paired

        out = fetch_primevul_paired(languages=set(lang), limit=limit)
    else:
        console.print(f"[red]Unknown dataset {dataset!r}. Use 'primevul' or 'primevul-paired'.[/red]")
        raise typer.Exit(1)
    console.print(f"Wrote processed splits under: {out}")


@app.command(name="harvest-cves")
def harvest_cves(
    since: str = typer.Option("2025-09-01", help="earliest NVD publish date (YYYY-MM-DD); after all model releases"),
    until: Optional[str] = typer.Option(None, help="latest publish date (default: today)"),
    out: Path = typer.Option(Path("data/processed/postcutoff/pairs.jsonl"), help="output JSONL of paired Samples"),
    cwe_from: Path = typer.Option(Path("data/processed/primevul"), help="restrict to CWEs seen in this PrimeVul dir"),
) -> None:
    """Build the post-cutoff ("unseen") paired CVE set for the contamination audit."""
    from .data.cve_harvest import harvest_postcutoff, parse_date
    from .data.schema import save_jsonl

    cwes: set[str] = set()
    for split in ("valid.jsonl", "test.jsonl", "test_paired.jsonl"):
        p = cwe_from / split
        if p.exists():
            for s in load_jsonl(p):
                if s.cwe:
                    cwes.update(c.strip() for c in str(s.cwe).split(",") if c.strip().startswith("CWE-"))
    console.print(f"CWE filter: {len(cwes)} types from {cwe_from}")
    samples, funnel = harvest_postcutoff(parse_date(since), parse_date(until) if until else None,
                                         cwe_filter=cwes or None, log=console.print)
    n = save_jsonl(samples, out)
    out.with_suffix(".funnel.json").write_text(json.dumps(funnel, indent=1))
    console.print(f"[green]Wrote {n} samples ({n // 2} pairs) -> {out}[/green]")
    for k, v in funnel.items():
        console.print(f"  {k}: {v}")


if __name__ == "__main__":
    app()
