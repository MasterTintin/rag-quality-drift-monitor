import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dotenv import load_dotenv

COMPLIANCE_ROOT = Path(
    os.getenv("COMPLIANCE_ROOT", r"D:\งาน\Documents\My Projects\compliance-rag-assistant")
)
if str(COMPLIANCE_ROOT) not in sys.path:
    sys.path.insert(0, str(COMPLIANCE_ROOT))

load_dotenv(REPO_ROOT / ".env", override=False)
load_dotenv(COMPLIANCE_ROOT / ".env", override=False)

from src.retrieval.embedder import LocalSentenceTransformerEmbedder
from src.retrieval.vector_store import QdrantVectorStore

from harness.replay import (
    load_golden_jsonl,
    make_compliance_rag_adapter,
    replay_golden_items,
    write_jsonl,
)
from rag_monitor.generators import build_generator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run RAG replay on golden dataset")
    parser.add_argument(
        "--provider",
        default=os.getenv("GENERATOR_PROVIDER", "anthropic"),
        help="Generator provider: anthropic, mock, ollama, gemini",
    )
    parser.add_argument(
        "--golden",
        type=Path,
        default=REPO_ROOT / "data" / "golden.jsonl",
        help="Path to golden JSONL file",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output JSONL path (defaults to runs/<provider>/v1_baseline.jsonl)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Run only first N items (recommended: --limit 1 for smoke test before full run)",
    )
    parser.add_argument("--app-version", default="v1")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--shadow-top-k", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    items = load_golden_jsonl(args.golden)
    if args.limit is not None:
        items = items[: args.limit]

    if not items:
        raise RuntimeError(f"No golden items loaded from {args.golden}")

    store = QdrantVectorStore(host="localhost", port=6333, collection_name="compliance_docs")
    store.create_collection_if_not_exists(vector_size=1024)

    # Pre-flight check
    info = store.client.get_collection("compliance_docs")
    points_count = info.points_count or 0
    if points_count == 0:
        raise RuntimeError(
            "Pre-flight check failed: Qdrant collection 'compliance_docs' has 0 points. "
            "Ingest documents first before calling paid LLM."
        )
    print(f"[Pre-flight OK] Qdrant 'compliance_docs' points_count={points_count}, items={len(items)}")

    embedder = LocalSentenceTransformerEmbedder(model_name="BAAI/bge-m3")
    generator = build_generator(args.provider)

    adapter = make_compliance_rag_adapter(
        embedder=embedder,
        vector_store=store,
        generator=generator,
    )

    out_path = args.out or (REPO_ROOT / "runs" / args.provider / f"{args.app_version}_baseline.jsonl")
    run_id = f"{args.app_version}-{args.provider}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"

    records = replay_golden_items(
        items,
        rag_fn=adapter,
        run_id=run_id,
        app_version=args.app_version,
        generator_model=generator.model_name,
        top_k=args.top_k,
        shadow_top_k=args.shadow_top_k,
        embedding_model="BAAI/bge-m3",
    )
    write_jsonl(out_path, records)
    print(
        f"Wrote {len(records)} replay records to {out_path} "
        f"(run_id={run_id}, generator={generator.model_name})"
    )


if __name__ == "__main__":
    main()