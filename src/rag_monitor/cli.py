from dataclasses import dataclass
import json
from pathlib import Path
import typer
import yaml

from rag_monitor.contracts import GoldenItem, LogRecord
from rag_monitor.evaluators.deterministic import evaluate_golden_item
from rag_monitor.normalize import normalize_thai_text
from rag_monitor.refusal import load_refusal_config

app = typer.Typer(help="RAG Quality & Drift Monitoring CLI")


@dataclass
class GateOutcome:
    exit_code: int
    deterministic_failures: list[str]
    infra_errors: list[str]
    quarantined_items: list[str]
    total_items: int
    passed_items: int


def _load_prefixes(path: Path) -> list[str]:
    if not path.exists():
        return ["กธ.", "สธ.", "ทจ.", "กจ.", "สจ.", "อจ.", "ฝจ.", "ธธ."]
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return data.get("prefixes", [])


def _load_thresholds(path: Path) -> dict:
    if not path.exists():
        return {"gate": {"max_over_refusal_rate": 0.05, "max_judge_error_rate": 0.05}}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def run_gate_evaluation(
    *,
    logs_path: Path,
    golden_path: Path,
    config_dir: Path = Path("config"),
    judge_error_count: int = 0,
) -> GateOutcome:
    prefixes = _load_prefixes(config_dir / "citation_patterns.yaml")
    refusal_phrases, hedge_markers = load_refusal_config(config_dir / "refusal_patterns.yaml")
    thresholds = _load_thresholds(config_dir / "thresholds.yaml")

    golden_by_query: dict[str, GoldenItem] = {}
    with golden_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                item = GoldenItem.model_validate(json.loads(line))
                key = normalize_thai_text(item.question, strip_all_whitespace=True)
                golden_by_query[key] = item

    records: list[LogRecord] = []
    seen_record_ids: set[str] = set()
    malformed_count = 0
    total_lines = 0

    with logs_path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f, start=1):
            raw = line.strip()
            if not raw:
                continue
            total_lines += 1
            try:
                rec = LogRecord.model_validate(json.loads(raw))
                if rec.record_id in seen_record_ids:
                    malformed_count += 1
                    typer.echo(f"[WARN] Duplicate record_id at line {idx}: {rec.record_id}", err=True)
                    continue
                seen_record_ids.add(rec.record_id)
                records.append(rec)
            except Exception as exc:
                malformed_count += 1
                typer.echo(f"[WARN] Malformed log row at line {idx}: {exc}", err=True)

    infra_errors: list[str] = []
    max_malformed_rate = thresholds.get("gate", {}).get("max_malformed_row_rate", 0.10)
    if total_lines > 0 and (malformed_count / total_lines) > max_malformed_rate:
        infra_errors.append(
            f"malformed_row_rate_exceeded: {malformed_count}/{total_lines} > {max_malformed_rate}"
        )

    evaluated_count = max(len(records), 1)
    max_judge_err_rate = thresholds.get("gate", {}).get("max_judge_error_rate", 0.05)
    if (judge_error_count / evaluated_count) > max_judge_err_rate:
        infra_errors.append(
            f"judge_error_rate_exceeded: {judge_error_count}/{len(records)} > {max_judge_err_rate}"
        )

    deterministic_failures: list[str] = []
    quarantined_items: list[str] = []
    passed_items = 0
    non_trap_total = 0
    over_refusal_count = 0

    for rec in records:
        q_key = normalize_thai_text(rec.query, strip_all_whitespace=True)
        g_item = golden_by_query.get(q_key)
        if g_item is None:
            infra_errors.append(f"unmatched_query_in_logs: {rec.query[:60]}")
            continue

        # ตรวจ per-document hash staleness quarantine
        retrieved_hash_map = {c.doc_id: c.source_doc_hash for c in rec.retrieved}
        stale_docs = [
            doc_id
            for doc_id, expected_hash in g_item.source_doc_hashes.items()
            if doc_id in retrieved_hash_map and retrieved_hash_map[doc_id] != expected_hash
        ]
        if stale_docs:
            quarantined_items.append(f"{g_item.id}: STALE_CORPUS_WARNING ({','.join(stale_docs)})")
            continue

        res = evaluate_golden_item(
            g_item,
            rec,
            prefixes=prefixes,
            refusal_phrases=refusal_phrases,
            hedge_markers=hedge_markers,
        )
        if g_item.stratum != "trap":
            non_trap_total += 1
            if res.refusal_state == "refusal":
                over_refusal_count += 1

        if res.passed:
            passed_items += 1
        else:
            deterministic_failures.extend(f"{g_item.id}: {r}" for r in res.reasons)

    max_over_refusal = thresholds.get("gate", {}).get("max_over_refusal_rate", 0.05)
    if non_trap_total > 0 and (over_refusal_count / non_trap_total) > max_over_refusal:
        deterministic_failures.append(
            f"over_refusal_rate_exceeded: {over_refusal_count}/{non_trap_total} > {max_over_refusal}"
        )

    if deterministic_failures:
        exit_code = 1
    elif infra_errors:
        exit_code = 2
    else:
        exit_code = 0

    return GateOutcome(
        exit_code=exit_code,
        deterministic_failures=deterministic_failures,
        infra_errors=infra_errors,
        quarantined_items=quarantined_items,
        total_items=len(records) - len(quarantined_items),
        passed_items=passed_items,
    )


@app.command("validate-logs")
def validate_logs(file: Path) -> None:
    valid = 0
    invalid = 0
    with file.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                LogRecord.model_validate(json.loads(line))
                valid += 1
            except Exception:
                invalid += 1
    typer.echo(f"valid={valid} invalid={invalid}")
    if invalid > 0:
        raise typer.Exit(code=2)


@app.command()
def gate(
    logs: Path = typer.Option(..., "--logs"),
    golden: Path = typer.Option(..., "--golden"),
    config_dir: Path = typer.Option(Path("config"), "--config-dir"),
    judge_errors: int = typer.Option(0, "--judge-errors"),
) -> None:
    outcome = run_gate_evaluation(
        logs_path=logs,
        golden_path=golden,
        config_dir=config_dir,
        judge_error_count=judge_errors,
    )
    typer.echo(
        json.dumps(
            {
                "exit_code": outcome.exit_code,
                "passed": outcome.passed_items,
                "total": outcome.total_items,
                "quarantined": outcome.quarantined_items,
                "deterministic_failures": outcome.deterministic_failures,
                "infra_errors": outcome.infra_errors,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    raise typer.Exit(code=outcome.exit_code)


if __name__ == "__main__":
    app()