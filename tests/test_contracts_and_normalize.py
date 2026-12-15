from datetime import datetime, timezone
import pytest
from pydantic import ValidationError
from rag_monitor.contracts import LogRecord
from rag_monitor.normalize import normalize_thai_text, canonicalize_citations, year_variants


def test_log_record_requires_timezone():
    with pytest.raises(ValidationError):
        LogRecord(
            record_id="1",
            run_id="r1",
            source="replay",
            timestamp=datetime(2026, 12, 15, 12, 0), 
            query="test",
            answer="ans",
            retrieved=[],
            latency_ms=100.0,
            app_version="v1",
            generator_model="claude-sonnet",
            prompt_hash="abc",
            top_k=5,
            embedding_model="bge-m3",
            corpus_snapshot_hash="snap1",
        )


def test_thai_normalization_preserves_amounts_and_fixes_vowels():
    # ทดสอบสระอำแยกส่วน (ํ + า) และวรรณยุกต์สลับที่
    broken = "ค\u0e4d\u0e32สั่ง และ ก\u0e48\u0e34ง"
    assert normalize_thai_text(broken) == "คำสั่ง และ กิ่ง"

    variants = year_variants("วงเงินไม่เกิน 2550 บาท")
    assert variants == ["วงเงินไม่เกิน 2550 บาท"]

    sec_variants = year_variants("ประกาศ ทจ.39/2566")
    assert "ประกาศ ทจ.39/2566" in sec_variants
    assert "ประกาศ ทจ.39/2023" in sec_variants


def test_citation_canonicalization():
    raw = "อ้างอิงตาม ทจ. 39 / 2564 และ กจ.12/2565"
    assert canonicalize_citations(raw, ["ทจ.", "กจ."]) == "อ้างอิงตาม ทจ.39/2564 และ กจ.12/2565"