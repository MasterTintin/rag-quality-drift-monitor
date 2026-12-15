from pathlib import Path
from typer.testing import CliRunner

from harness.replay import make_compliance_rag_adapter, replay_golden_items, write_jsonl
from rag_monitor.cli import app
from rag_monitor.contracts import Assertion, GoldenItem
from rag_monitor.refusal import detect_refusal_state

runner = CliRunner()


class FakeEmbedder:
    def embed_text(self, text: str) -> list[float]:
        return [0.1, 0.2, 0.3]


class FakeVectorStore:
    def __init__(self, hits: list[dict]):
        self._hits = hits

    def search_similar(self, query_vector: list[float], top_k: int = 5):
        return self._hits[:top_k]


class FakeGenerator:
    def __init__(self, answer: str):
        self._answer = answer

    def generate_answer(self, question: str, retrieved_chunks: list[dict]):
        if not retrieved_chunks:
            return {"answer": "ไม่พบข้อมูลที่เกี่ยวข้องในเอกสารที่มี", "sources": {}}
        return {
            "answer": self._answer,
            "sources": {
                "1": {
                    "document_id": retrieved_chunks[0]["payload"]["document_id"],
                    "page_number": retrieved_chunks[0]["payload"]["page_number"],
                }
            },
        }


def test_real_sec_output_and_gate_exit_codes(tmp_path: Path):
    prefixes = ["กธ.", "สธ.", "ทจ."]
    refusals = ["ไม่พบข้อมูลที่เกี่ยวข้องในเอกสารที่มี", "ไม่พบข้อมูล"]
    hedges = ["ขึ้นอยู่กับ", "เว้นแต่"]

    # 1. ทดสอบคำตอบจริงจาก demo.py
    real_answer = (
        "ประกาศที่ใช้บังคับในปัจจุบันคือ ประกาศคณะกรรมการกำกับหลักทรัพย์และตลาดหลักทรัพย์ "
        "ที่ กธ. 30/2567 เรื่อง การดำรงเงินกองทุนของผู้ประกอบธุรกิจ (ฉบับที่ 4) [1] "
        "แก้ไขเพิ่มเติมประกาศแม่ กธ. 26/2563 มีผลใช้บังคับตั้งแต่วันที่ 1 พฤศจิกายน 2567 [2]"
    )
    assert (
        detect_refusal_state(
            real_answer,
            prefixes=prefixes,
            refusal_phrases=refusals,
            hedge_markers=hedges,
            num_retrieved=2,
        )
        == "answer"
    )

    golden_item = GoldenItem(
        id="q001",
        stratum="direct",
        question="การดำรงเงินกองทุนของผู้ประกอบธุรกิจฉบับปัจจุบันคือฉบับไหน?",
        expected_behavior="answer",
        required_doc_ids=["sec_10426_amendment4"],
        source_doc_hashes={"sec_10426_amendment4": "hash-v1"},
        effective_date="2024-11-01",
        must_include=[
            Assertion(kind="substring", pattern="กธ. 30/2567", description="ระบุประกาศปัจจุบัน"),
            Assertion(kind="substring", pattern="2567", description="ระบุปีที่มีผลใช้บังคับ"),
        ],
        must_not_claim=[
            Assertion(kind="substring", pattern="ประกาศ สธ.", description="ห้ามสับสนกับกลุ่ม สธ."),
        ],
    )
    golden_path = tmp_path / "golden.jsonl"
    golden_path.write_text(golden_item.model_dump_json() + "\n", encoding="utf-8")

    hits = [
        {"score": 0.91, "payload": {"document_id": "sec_10426_amendment4", "page_number": 1, "text": "..."}},
        {"score": 0.85, "payload": {"document_id": "sec_10426_amendment4", "page_number": 5, "text": "..."}},
    ]

    # 2. เคสผ่าน (exit 0) ผ่าน Adapter จริง
    good_adapter = make_compliance_rag_adapter(
        embedder=FakeEmbedder(),
        vector_store=FakeVectorStore(hits),
        generator=FakeGenerator(real_answer),
        doc_hashes={"sec_10426_amendment4": "hash-v1"},
    )
    good_records = replay_golden_items([golden_item], rag_fn=good_adapter, run_id="v1-run")
    good_logs = tmp_path / "v1.jsonl"
    write_jsonl(good_logs, good_records)

    res_ok = runner.invoke(app, ["gate", "--logs", str(good_logs), "--golden", str(golden_path)])
    assert res_ok.exit_code == 0

    # 3. เคสพัง (exit 1) + Judge Error (exit 2) -> exit 1
    bad_adapter = make_compliance_rag_adapter(
        embedder=FakeEmbedder(),
        vector_store=FakeVectorStore(hits),
        generator=FakeGenerator("อ้างอิงตาม ประกาศ สธ. 99/2567 [1]"),
        doc_hashes={"sec_10426_amendment4": "hash-v1"},
    )
    bad_records = replay_golden_items([golden_item], rag_fn=bad_adapter, run_id="v2b-run")
    bad_logs = tmp_path / "v2b.jsonl"
    write_jsonl(bad_logs, bad_records)

    res_both = runner.invoke(
        app,
        ["gate", "--logs", str(bad_logs), "--golden", str(golden_path), "--judge-errors", "1"],
    )
    assert res_both.exit_code == 1
    assert "must_not_claim_hit" in res_both.stdout
    assert "judge_error_rate_exceeded" in res_both.stdout

    # 4. เคสเอกสารโดนแก้ไข hash เปลี่ยน -> ต้อง Quarantine ไม่นับเป็น fail
    stale_adapter = make_compliance_rag_adapter(
        embedder=FakeEmbedder(),
        vector_store=FakeVectorStore(hits),
        generator=FakeGenerator("คำตอบเก่า"),
        doc_hashes={"sec_10426_amendment4": "hash-amended-v2"},
    )
    stale_records = replay_golden_items([golden_item], rag_fn=stale_adapter, run_id="stale-run")
    stale_logs = tmp_path / "stale.jsonl"
    write_jsonl(stale_logs, stale_records)

    res_stale = runner.invoke(app, ["gate", "--logs", str(stale_logs), "--golden", str(golden_path)])
    assert res_stale.exit_code == 0
    assert "STALE_CORPUS_WARNING" in res_stale.stdout