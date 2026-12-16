from dataclasses import dataclass
import math

from ..contracts import GoldenItem, RetrievedChunk


@dataclass
class RetrievalMetrics:
    item_id: str
    stratum: str
    k: int
    recall_at_k: float
    mrr_at_k: float
    ndcg_at_k: float
    hit_doc_ids: list[str]
    missing_doc_ids: list[str]


def evaluate_retrieval(
    item: GoldenItem,
    chunks: list[RetrievedChunk],
    *,
    k: int | None = None,
) -> RetrievalMetrics | None:
    """
    คำนวณ Recall@k, MRR@k และ nDCG@k โดย deduplicate doc_id ตามลำดับ rank แรกที่เจอ
    คืนค่า None สำหรับ item ที่ไม่มี required_doc_ids (เช่น stratum == 'trap')
    """
    if not item.required_doc_ids:
        return None

    cutoff = k if k is not None else len(chunks)
    top_chunks = sorted(chunks, key=lambda c: c.rank)[:cutoff]

    ranked_unique_docs: list[str] = []
    seen: set[str] = set()
    for ch in top_chunks:
        if ch.doc_id not in seen:
            seen.add(ch.doc_id)
            ranked_unique_docs.append(ch.doc_id)

    required_set = set(item.required_doc_ids)
    hit_docs = [doc_id for doc_id in ranked_unique_docs if doc_id in required_set]
    missing_docs = [doc_id for doc_id in item.required_doc_ids if doc_id not in seen]

    # 1. Recall@k
    recall = len(hit_docs) / len(required_set)

    # 2. MRR@k
    mrr = 0.0
    for idx, doc_id in enumerate(ranked_unique_docs, start=1):
        if doc_id in required_set:
            mrr = 1.0 / idx
            break

    # 3. Binary nDCG@k
    dcg = 0.0
    for idx, doc_id in enumerate(ranked_unique_docs, start=1):
        if doc_id in required_set:
            dcg += 1.0 / math.log2(idx + 1)

    ideal_hits = min(len(required_set), cutoff)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    ndcg = (dcg / idcg) if idcg > 0 else 0.0

    return RetrievalMetrics(
        item_id=item.id,
        stratum=item.stratum,
        k=cutoff,
        recall_at_k=recall,
        mrr_at_k=mrr,
        ndcg_at_k=ndcg,
        hit_doc_ids=hit_docs,
        missing_doc_ids=missing_docs,
    )