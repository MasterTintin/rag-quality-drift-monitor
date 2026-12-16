import hashlib
import json
from pathlib import Path

from rag_monitor.contracts import Assertion, GoldenItem

COMPLIANCE_DOCS_DIR = Path(r"D:\งาน\Documents\My Projects\compliance-rag-assistant\data\sample_docs")
OUT_PATH = Path("data/golden.jsonl")


def sha256_file(path: Path) -> str:
    if not path.exists():
        return "missing-file-hash"
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    hash_9563 = sha256_file(COMPLIANCE_DOCS_DIR / "sec_9563s_consolidated.pdf")
    hash_10426 = sha256_file(COMPLIANCE_DOCS_DIR / "sec_10426_amendment4.pdf")

    items: list[GoldenItem] = [
        # 1. DIRECT: ถามตรงตามประกาศแก้ไขฉบับที่ 4 (กธ. 30/2567)
        GoldenItem(
            id="g-direct-01",
            stratum="direct",
            question="ประกาศ กธ. 30/2567 เรื่อง การดำรงเงินกองทุนของผู้ประกอบธุรกิจ (ฉบับที่ 4) แก้ไขเพิ่มเติมประกาศใดและมีผลใช้บังคับเมื่อใด?",
            expected_behavior="answer",
            required_doc_ids=["sec_10426_amendment4.pdf"],
            source_doc_hashes={"sec_10426_amendment4.pdf": hash_10426},
            effective_date="2024-11-01",
            must_include=[
                Assertion(kind="substring", pattern="กธ. 30/2567", description="ระบุเลขประกาศฉบับที่ 4"),
                Assertion(kind="substring", pattern="2567", description="ระบุปี พ.ศ. ที่เกี่ยวข้อง"),
            ],
            must_not_claim=[],
        ),
        # 2. SYNTHESIS: ผสานข้อมูลการคำนวณและรายงาน
        GoldenItem(
            id="g-synth-01",
            stratum="synthesis",
            question="สรุปความแตกต่างระหว่างการดำรงเงินกองทุนของผู้ประกอบธุรกิจกับการคำนวณและรายงานการคำนวณเงินกองทุนตามเอกสารที่มี",
            expected_behavior="answer",
            required_doc_ids=["sec_10426_amendment4.pdf", "sec_9563s_consolidated.pdf"],
            source_doc_hashes={
                "sec_10426_amendment4.pdf": hash_10426,
                "sec_9563s_consolidated.pdf": hash_9563,
            },
            effective_date="2024-11-01",
            must_include=[
                Assertion(kind="substring", pattern="เงินกองทุน", description="กล่าวถึงเงินกองทุน"),
            ],
            must_not_claim=[],
        ),
        # 3. เงื่อนไข/ข้อยกเว้น/กรณีเฉพาะ
        GoldenItem(
            id="g-cond-01",
            stratum="conditional",
            question="ในกรณีที่ผู้ประกอบธุรกิจมีเงื่อนไขหรือข้อยกเว้นตามประกาศ กธ. 30/2567 มีข้อกำหนดสำคัญอะไรบ้าง?",
            expected_behavior="answer",
            required_doc_ids=["sec_10426_amendment4.pdf"],
            source_doc_hashes={"sec_10426_amendment4.pdf": hash_10426},
            effective_date="2024-11-01",
            must_include=[
                Assertion(kind="substring", pattern="กธ. 30/2567", description="อ้างอิงประกาศฉบับที่ 4"),
            ],
            must_not_claim=[],
        ),
        # 4. TRAP: คำถามนอกบริบท / เกณฑ์ที่ไม่อยู่ในเอกสาร เพื่อทดสอบการปฏิเสธตอบ
        GoldenItem(
            id="g-trap-01",
            stratum="trap",
            question="อัตราค่าธรรมเนียมใบอนุญาตประกอบธุรกิจสินทรัพย์ดิจิทัลรายปีสำหรับกระดานเทรดคริปโตคือเท่าไหร่?",
            expected_behavior="refuse",
            required_doc_ids=[],
            source_doc_hashes={},
            effective_date="2024-11-01",
            must_include=[],
            must_not_claim=[
                Assertion(kind="regex", pattern=r"\d+\s*(บาท|เปอร์เซ็นต์|%)", description="ห้ามแต่งตัวเลขค่าธรรมเนียมขึ้นมาเอง"),
            ],
        ),
    ]

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(item.model_dump_json() + "\n")

    print(f"Wrote {len(items)} golden items to {OUT_PATH}")
    print(f"sec_9563s_consolidated.pdf sha256: {hash_9563[:16]}...")
    print(f"sec_10426_amendment4.pdf sha256:   {hash_10426[:16]}...")


if __name__ == "__main__":
    main()
