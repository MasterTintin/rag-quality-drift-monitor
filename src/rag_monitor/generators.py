from __future__ import annotations

from abc import ABC, abstractmethod
import os
from typing import Any

import httpx


class BaseGenerator(ABC):
    model_name: str

    @abstractmethod
    def generate_answer(
        self,
        *,
        question: str,
        retrieved_chunks: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """คืนค่า dict ที่มี key 'answer' (str) และ 'sources' (dict)"""


def _build_sources(retrieved_chunks: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    sources: dict[str, dict[str, Any]] = {}
    for idx, hit in enumerate(retrieved_chunks, start=1):
        payload = hit.get("payload") or {}
        sources[str(idx)] = {
            "document_id": payload.get("document_id") or payload.get("doc_id") or "unknown",
            "page_number": payload.get("page_number"),
            "section_title": payload.get("section_title"),
        }
    return sources


class AnthropicGenerator(BaseGenerator):
    """เรียกใช้ ComplianceAnswerGenerator (Claude) ของ compliance-rag-assistant"""

    def __init__(self, model: str | None = None) -> None:
        from src.generation.generator import ComplianceAnswerGenerator

        self._inner = ComplianceAnswerGenerator()
        self.model_name = model or getattr(self._inner, "model", "claude-sonnet-4-6")

    def generate_answer(
        self,
        *,
        question: str,
        retrieved_chunks: list[dict[str, Any]],
    ) -> dict[str, Any]:
        return self._inner.generate_answer(
            question=question,
            retrieved_chunks=retrieved_chunks,
        )


class MockExtractiveGenerator(BaseGenerator):
    """โหมดออฟไลน์ฟรี 100%"""

    def __init__(self, max_chunks: int = 3, snippet_chars: int = 240) -> None:
        self.model_name = "mock-extractive-v1"
        self.max_chunks = max_chunks
        self.snippet_chars = snippet_chars

    def generate_answer(
        self,
        *,
        question: str,
        retrieved_chunks: list[dict[str, Any]],
    ) -> dict[str, Any]:
        if not retrieved_chunks:
            return {
                "answer": f"[mock-extractive] ไม่พบข้อมูลอ้างอิงที่เกี่ยวข้องกับคำถาม: {question}",
                "sources": {},
            }

        lines: list[str] = []
        for idx, hit in enumerate(retrieved_chunks[: self.max_chunks], start=1):
            payload = hit.get("payload") or {}
            doc_id = payload.get("document_id") or payload.get("doc_id") or "unknown"
            page = payload.get("page_number", "-")
            text = " ".join(str(payload.get("text") or payload.get("content") or "").split())
            lines.append(f"[{idx}] ({doc_id}, p.{page}): {text[: self.snippet_chars]}")

        return {
            "answer": "[mock-extractive] สรุปจากบริบทที่ค้นพบ:\n" + "\n".join(lines),
            "sources": _build_sources(retrieved_chunks),
        }


class OllamaGenerator(BaseGenerator):
    """เรียก Local LLM ผ่าน Ollama บนเครื่องตัวเอง"""

    def __init__(
        self,
        model: str = "qwen2.5:7b",
        base_url: str = "http://localhost:11434",
        timeout_s: float = 120.0,
    ) -> None:
        self.model_name = f"ollama:{model}"
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    def generate_answer(
        self,
        *,
        question: str,
        retrieved_chunks: list[dict[str, Any]],
    ) -> dict[str, Any]:
        context_blocks: list[str] = []
        for idx, hit in enumerate(retrieved_chunks, start=1):
            payload = hit.get("payload") or {}
            doc_id = payload.get("document_id") or payload.get("doc_id") or "unknown"
            page = payload.get("page_number", "-")
            text = str(payload.get("text") or payload.get("content") or "")
            context_blocks.append(f"[{idx}] ({doc_id}, p.{page})\n{text}")

        prompt = (
            "คุณเป็นผู้ช่วยด้าน Compliance ตอบคำถามโดยอ้างอิงเฉพาะข้อมูลที่ให้มาเท่านั้น "
            "ระบุเลขที่อ้างอิง [1], [2] ในคำตอบ และหากข้อมูลไม่เพียงพอให้แจ้งว่าไม่พบข้อมูลที่ยืนยันได้\n\n"
            f"บริบทอ้างอิง:\n{'\n\n'.join(context_blocks)}\n\n"
            f"คำถาม: {question}"
        )

        resp = httpx.post(
            f"{self.base_url}/api/generate",
            json={
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.1},
            },
            timeout=self.timeout_s,
        )
        resp.raise_for_status()
        data = resp.json()

        return {
            "answer": str(data.get("response", "")),
            "sources": _build_sources(retrieved_chunks),
        }


class GeminiGenerator(BaseGenerator):
    """เรียก Gemini API ผ่าน google-genai SDK"""

    def __init__(self, api_key: str, model: str = "gemini-2.5-flash") -> None:
        from google import genai

        self.model_name = f"gemini:{model}"
        self.model = model
        self._client = genai.Client(api_key=api_key)

    def generate_answer(
        self,
        *,
        question: str,
        retrieved_chunks: list[dict[str, Any]],
    ) -> dict[str, Any]:
        context_blocks: list[str] = []
        for idx, hit in enumerate(retrieved_chunks, start=1):
            payload = hit.get("payload") or {}
            doc_id = payload.get("document_id") or payload.get("doc_id") or "unknown"
            page = payload.get("page_number", "-")
            text = str(payload.get("text") or payload.get("content") or "")
            context_blocks.append(f"[{idx}] ({doc_id}, p.{page})\n{text}")

        prompt = (
            "ตอบคำถามด้าน Compliance "
            "หากไม่มีข้อมูลเพียงพอให้ตอบว่าไม่พบข้อมูลในเอกสาร\n\n"
            f"บริบท:\n{'\n\n'.join(context_blocks)}\n\n"
            f"คำถาม: {question}"
        )

        response = self._client.models.generate_content(
            model=self.model,
            contents=prompt,
        )
        return {
            "answer": str(response.text or ""),
            "sources": _build_sources(retrieved_chunks),
        }


def build_generator(provider: str | None = None) -> BaseGenerator:
    chosen = (provider or os.getenv("GENERATOR_PROVIDER") or "anthropic").strip().lower()

    if chosen == "anthropic":
        return AnthropicGenerator()

    if chosen in {"mock", "extractive", "stub"}:
        return MockExtractiveGenerator()

    if chosen == "ollama":
        model = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        return OllamaGenerator(model=model, base_url=base_url)

    if chosen == "gemini":
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("Missing GEMINI_API_KEY (or GOOGLE_API_KEY) for provider='gemini'")
        model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        return GeminiGenerator(api_key=api_key, model=model)

    raise ValueError(
        f"Unsupported GENERATOR_PROVIDER='{chosen}'. Use one of: anthropic, mock, ollama, gemini."
    )