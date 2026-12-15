from collections.abc import Callable
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
from typing import Any
import uuid

from rag_monitor.contracts import GoldenItem, LogRecord, RetrievedChunk

RagAdapterFn = Callable[[str, int, int], tuple[str, list[RetrievedChunk], list[RetrievedChunk] | None]]


def compute_text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def make_compliance_rag_adapter(
    *,
    embedder: Any,
    vector_store: Any,
    generator: Any,
    doc_hashes: dict[str, str] | None = None,
) -> RagAdapterFn:
    """
    Adapter เชื่อมเข้ากับ LocalSentenceTransformerEmbedder, QdrantVectorStore
    และ ComplianceAnswerGenerator ของโปรเจกต์ compliance-rag-assistant โดยไม่ต้องแก้โค้ดหลัก
    """
    doc_hashes = doc_hashes or {}

    def _to_retrieved_chunks(raw_hits: list[dict[str, Any]]) -> list[RetrievedChunk]:
        chunks: list[RetrievedChunk] = []
        for rank, hit in enumerate(raw_hits, start=1):
            payload = hit.get("payload", {})
            doc_id = str(payload.get("document_id", "unknown"))
            fallback_hash = compute_text_hash(str(payload.get("text", doc_id)))
            chunks.append(
                RetrievedChunk(
                    doc_id=doc_id,
                    source_doc_hash=doc_hashes.get(doc_id, fallback_hash),
                    score=float(hit.get("score", 0.0)),
                    rank=rank,
                )
            )
        return chunks

    def _adapter(
        question: str,
        top_k: int,
        shadow_top_k: int,
    ) -> tuple[str, list[RetrievedChunk], list[RetrievedChunk] | None]:
        query_vec = embedder.embed_text(question)

        fetch_k = max(top_k, shadow_top_k)
        raw_all = vector_store.search_similar(query_vec, top_k=fetch_k)
        raw_primary = raw_all[:top_k]

        gen_out = generator.generate_answer(question=question, retrieved_chunks=raw_primary)
        answer_text = str(gen_out.get("answer", ""))

        primary_chunks = _to_retrieved_chunks(raw_primary)
        shadow_chunks = _to_retrieved_chunks(raw_all) if shadow_top_k > 0 else None
        return answer_text, primary_chunks, shadow_chunks

    return _adapter


def replay_golden_items(
    items: list[GoldenItem],
    *,
    rag_fn: RagAdapterFn,
    run_id: str,
    app_version: str = "v1",
    generator_model: str = "claude-sonnet-4-6",
    prompt_hash: str = "v1-locked",
    top_k: int = 5,
    shadow_top_k: int = 10,
    embedding_model: str = "BAAI/bge-m3",
    corpus_snapshot_hash: str = "snapshot-v0",
) -> list[LogRecord]:
    records: list[LogRecord] = []
    for item in items:
        start = time.perf_counter()
        answer, retrieved, shadow = rag_fn(item.question, top_k, shadow_top_k)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        records.append(
            LogRecord(
                record_id=str(uuid.uuid4()),
                run_id=run_id,
                source="replay",
                timestamp=datetime.now(timezone.utc),
                query=item.question,
                answer=answer,
                retrieved=retrieved,
                shadow_retrieved=shadow,
                latency_ms=elapsed_ms,
                app_version=app_version,
                generator_model=generator_model,
                prompt_hash=prompt_hash,
                top_k=top_k,
                embedding_model=embedding_model,
                corpus_snapshot_hash=corpus_snapshot_hash,
            )
        )
    return records


def write_jsonl(path: Path, records: list[LogRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(rec.model_dump_json() + "\n")


def load_golden_jsonl(path: Path) -> list[GoldenItem]:
    items: list[GoldenItem] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(GoldenItem.model_validate(json.loads(line)))
    return items