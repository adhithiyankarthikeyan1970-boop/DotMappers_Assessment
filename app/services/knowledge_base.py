"""Local AI knowledge base ingestion, chunking, vector indexing, and semantic retrieval."""

from __future__ import annotations

import json
import logging
import math
import re
from pathlib import Path
from typing import Any, Optional

from app.mcp.schemas import (
    GetDocumentSectionOutput,
    SearchEvidenceMatch,
    SearchKnowledgeBaseOutput,
)
from app.services.embeddings import LocalEmbeddingService

logger = logging.getLogger(__name__)

# Chunking rationale:
# CHUNK_SIZE = 750 chars (~125-160 tokens) isolates coherent technical paragraphs and claims
# without diluting semantic similarity across unrelated subsections.
# CHUNK_OVERLAP = 150 chars (20%) preserves sentence continuity and cross-boundary citations.
DEFAULT_CHUNK_SIZE = 750
DEFAULT_CHUNK_OVERLAP = 150


class KnowledgeBaseService:
    """Manages local PDF/Markdown/TXT ingestion, ChromaDB indexing, and retrieval."""

    def __init__(
        self,
        documents_dir: Path,
        vector_store_dir: Path,
        embedding_service: LocalEmbeddingService,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    ) -> None:
        self.documents_dir = Path(documents_dir).resolve()
        self.vector_store_dir = Path(vector_store_dir).resolve()
        self.documents_dir.mkdir(parents=True, exist_ok=True)
        self.vector_store_dir.mkdir(parents=True, exist_ok=True)
        self.embedding_service = embedding_service
        self.chunk_size = max(200, chunk_size)
        self.chunk_overlap = min(max(0, chunk_overlap), self.chunk_size // 2)

        self.index_meta_path = self.vector_store_dir / "kb_index.json"
        self.sources_manifest_path = self.documents_dir / "sources_manifest.json"

        self._client = None
        self._collection = None
        self.vector_backend = "chromadb"
        self._memory_vectors: dict[str, list[float]] = {}
        self._init_vector_backend()
        self._metadata_store: dict[str, Any] = self._load_metadata_store()

    def _init_vector_backend(self) -> None:
        """Initialize persistent ChromaDB client with documented in-memory fallback."""
        try:
            import chromadb

            self._client = chromadb.PersistentClient(path=str(self.vector_store_dir))
            self._collection = self._client.get_or_create_collection(
                name="ai_research_kb",
                metadata={"hnsw:space": "cosine"},
            )
            self.vector_backend = "chromadb"
        except Exception as exc:
            logger.warning(
                "ChromaDB unavailable (%s); activating documented in-memory cosine fallback.",
                exc,
            )
            self._client = None
            self._collection = None
            self.vector_backend = "in-memory-fallback"

    def _load_metadata_store(self) -> dict[str, Any]:
        if self.index_meta_path.exists():
            try:
                return json.loads(self.index_meta_path.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning("Failed to load kb_index.json (%s); starting empty", exc)
        return {"documents": {}, "chunks": {}}

    def _save_metadata_store(self) -> None:
        self.index_meta_path.write_text(
            json.dumps(self._metadata_store, indent=2),
            encoding="utf-8",
        )

    def _load_sources_manifest(self) -> dict[str, dict[str, Any]]:
        if self.sources_manifest_path.exists():
            try:
                data = json.loads(self.sources_manifest_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except Exception as exc:
                logger.warning("Failed to parse sources_manifest.json: %s", exc)
        return {}

    def _safe_doc_path(self, file_path: Path) -> Path:
        resolved = Path(file_path).resolve()
        resolved.relative_to(self.documents_dir)
        return resolved

    @staticmethod
    def _sanitize_document_text(text: str) -> str:
        """Normalize whitespace and strip control chars; documents are untrusted data."""
        cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)
        cleaned = re.sub(r"\r\n?", "\n", cleaned)
        cleaned = re.sub(r"[ \t]+", " ", cleaned)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        return cleaned.strip()

    @staticmethod
    def _extract_pdf_pages(file_path: Path) -> list[tuple[int, str]]:
        """Extract 1-indexed PDF pages via PyMuPDF with pdfplumber/pypdfium2 fallbacks."""
        try:
            import fitz  # type: ignore

            pages: list[tuple[int, str]] = []
            with fitz.open(str(file_path)) as doc:
                for idx, page in enumerate(doc, start=1):
                    text = KnowledgeBaseService._sanitize_document_text(page.get_text("text") or "")
                    if text:
                        pages.append((idx, text))
            return pages
        except Exception as fitz_exc:
            logger.info("PyMuPDF unavailable for %s (%s); trying pdfplumber", file_path.name, fitz_exc)

        try:
            import pdfplumber  # type: ignore

            pages = []
            with pdfplumber.open(str(file_path)) as pdf:
                for idx, page in enumerate(pdf.pages, start=1):
                    text = KnowledgeBaseService._sanitize_document_text(page.extract_text() or "")
                    if text:
                        pages.append((idx, text))
            return pages
        except Exception as plumber_exc:
            logger.info("pdfplumber unavailable for %s (%s); trying pypdfium2", file_path.name, plumber_exc)

        import pypdfium2 as pdfium  # type: ignore

        pages = []
        pdf = pdfium.PdfDocument(str(file_path))
        try:
            for idx in range(len(pdf)):
                page = pdf[idx]
                textpage = page.get_textpage()
                text = KnowledgeBaseService._sanitize_document_text(textpage.get_text_range() or "")
                if text:
                    pages.append((idx + 1, text))
        finally:
            pdf.close()
        return pages

    @staticmethod
    def _extract_text_pages(file_path: Path) -> list[tuple[int, str]]:
        """Extract 1-indexed pages from Markdown/TXT files using explicit page markers or char windows."""
        raw = file_path.read_text(encoding="utf-8", errors="replace")
        # Support explicit <!-- PAGE N --> or --- PAGE N --- markers if authored
        marker_pattern = re.compile(r"(?:<!--\s*PAGE\s+(\d+)\s*-->|^---\s*Page\s+(\d+)\s*---$)", re.IGNORECASE | re.MULTILINE)
        matches = list(marker_pattern.finditer(raw))
        if matches:
            pages: list[tuple[int, str]] = []
            for i, match in enumerate(matches):
                page_num = int(match.group(1) or match.group(2))
                start = match.end()
                end = matches[i + 1].start() if i + 1 < len(matches) else len(raw)
                body = KnowledgeBaseService._sanitize_document_text(raw[start:end])
                if body:
                    pages.append((page_num, body))
            if pages:
                return pages

        # Otherwise split into deterministic ~2200-character virtual pages on paragraph boundaries
        cleaned = KnowledgeBaseService._sanitize_document_text(raw)
        if not cleaned:
            return []
        paragraphs = cleaned.split("\n\n")
        pages = []
        current: list[str] = []
        current_len = 0
        page_num = 1
        for para in paragraphs:
            if current and current_len + len(para) > 2200:
                pages.append((page_num, "\n\n".join(current)))
                page_num += 1
                current = [para]
                current_len = len(para)
            else:
                current.append(para)
                current_len += len(para) + 2
        if current:
            pages.append((page_num, "\n\n".join(current)))
        return pages

    def _chunk_page_text(self, text: str) -> list[str]:
        """Split a page into overlapping chunks while respecting sentence boundaries."""
        if len(text) <= self.chunk_size:
            return [text]

        chunks: list[str] = []
        start = 0
        step_floor = max(100, self.chunk_size - self.chunk_overlap)
        while start < len(text):
            end = min(len(text), start + self.chunk_size)
            if end < len(text):
                # Prefer breaking on paragraph or sentence boundary near the end of the window
                window = text[start:end]
                boundary = max(
                    window.rfind("\n\n"),
                    window.rfind(". "),
                    window.rfind("? "),
                    window.rfind("! "),
                )
                if boundary > self.chunk_size // 2:
                    end = start + boundary + 1
            snippet = text[start:end].strip()
            if snippet:
                chunks.append(snippet)
            if end >= len(text):
                break
            next_start = max(start + step_floor, end - self.chunk_overlap)
            start = next_start
        return chunks

    @staticmethod
    def _detect_section_title(text: str, fallback: str) -> str:
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("#"):
                return stripped.lstrip("#").strip()[:120]
            if len(stripped) <= 90 and stripped.isupper() and len(stripped) > 4:
                return stripped.title()
        return fallback

    def ingest_directory(self, clear_existing: bool = False) -> dict[str, Any]:
        """Ingest all supported documents (.pdf, .md, .txt) in `documents_dir`."""
        if clear_existing:
            self.clear_index()

        manifest = self._load_sources_manifest()
        files = sorted(
            p for p in self.documents_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {".pdf", ".md", ".txt"}
        )

        ingested_docs = 0
        total_pages = 0
        total_chunks = 0
        errors: list[str] = []

        all_ids: list[str] = []
        all_texts: list[str] = []
        all_metadatas: list[dict[str, Any]] = []

        for file_path in files:
            try:
                safe_path = self._safe_doc_path(file_path)
                doc_id = safe_path.stem
                suffix = safe_path.suffix.lower()
                if suffix == ".pdf":
                    pages = self._extract_pdf_pages(safe_path)
                else:
                    pages = self._extract_text_pages(safe_path)

                if not pages:
                    continue

                doc_meta = manifest.get(safe_path.name, {})
                subject = str(doc_meta.get("subject", "ai-research"))
                source_url = str(doc_meta.get("source_url", "local"))
                title = str(doc_meta.get("title", doc_id.replace("_", " ").title()))

                doc_chunk_ids: list[str] = []
                for page_number, page_text in pages:
                    page_section = self._detect_section_title(page_text, f"Page {page_number}")
                    page_chunks = self._chunk_page_text(page_text)
                    for c_idx, chunk_text in enumerate(page_chunks, start=1):
                        chunk_id = f"{doc_id}_p{page_number:03d}_c{c_idx:02d}"
                        section_id = f"{doc_id}_sec_p{page_number:03d}"
                        chunk_meta = {
                            "chunk_id": chunk_id,
                            "document_id": doc_id,
                            "document_name": safe_path.name,
                            "title": title,
                            "subject": subject,
                            "source_url": source_url,
                            "page_number": page_number,
                            "section_id": section_id,
                            "section_title": page_section,
                        }
                        self._metadata_store["chunks"][chunk_id] = {
                            **chunk_meta,
                            "text": chunk_text,
                        }
                        doc_chunk_ids.append(chunk_id)
                        all_ids.append(chunk_id)
                        all_texts.append(chunk_text)
                        all_metadatas.append(chunk_meta)

                self._metadata_store["documents"][doc_id] = {
                    "document_id": doc_id,
                    "document_name": safe_path.name,
                    "title": title,
                    "subject": subject,
                    "source_url": source_url,
                    "page_count": len(pages),
                    "chunk_count": len(doc_chunk_ids),
                    "chunk_ids": doc_chunk_ids,
                }
                ingested_docs += 1
                total_pages += len(pages)
                total_chunks += len(doc_chunk_ids)
            except Exception as exc:
                logger.exception("Failed ingesting %s", file_path.name)
                errors.append(f"{file_path.name}: {exc}")

        if all_ids:
            embeddings = self.embedding_service.embed_documents(all_texts)
            for cid, vec in zip(all_ids, embeddings):
                self._memory_vectors[cid] = vec

            if self._collection is not None:
                try:
                    batch_size = 100
                    for i in range(0, len(all_ids), batch_size):
                        self._collection.upsert(
                            ids=all_ids[i : i + batch_size],
                            documents=all_texts[i : i + batch_size],
                            embeddings=embeddings[i : i + batch_size],
                            metadatas=all_metadatas[i : i + batch_size],
                        )
                except Exception as exc:
                    logger.warning("ChromaDB upsert failed (%s); keeping in-memory vector fallback", exc)
                    self.vector_backend = "in-memory-fallback"

        self._save_metadata_store()
        return {
            "documents_ingested": ingested_docs,
            "total_pages": total_pages,
            "total_chunks": total_chunks,
            "embedding_backend": self.embedding_service.backend_name,
            "vector_backend": self.vector_backend,
            "errors": errors,
        }

    def clear_index(self) -> None:
        """Reset Chroma collection and local metadata index."""
        if self._client is not None:
            try:
                self._client.delete_collection("ai_research_kb")
            except Exception:
                pass
            try:
                self._collection = self._client.get_or_create_collection(
                    name="ai_research_kb",
                    metadata={"hnsw:space": "cosine"},
                )
            except Exception:
                self._collection = None
                self.vector_backend = "in-memory-fallback"
        self._memory_vectors = {}
        self._metadata_store = {"documents": {}, "chunks": {}}
        self._save_metadata_store()

    def ensure_indexed(self) -> dict[str, Any]:
        """Ingest documents automatically if the vector index is currently empty."""
        if self.get_stats()["document_count"] == 0:
            doc_files = [
                p for p in self.documents_dir.iterdir()
                if p.is_file() and p.suffix.lower() in {".pdf", ".md", ".txt"}
            ]
            if doc_files:
                return self.ingest_directory()
        return self.get_stats()

    def get_stats(self) -> dict[str, Any]:
        """Return live document, page, and chunk statistics."""
        docs = self._metadata_store.get("documents", {})
        total_pages = sum(int(d.get("page_count", 0)) for d in docs.values())
        total_chunks = len(self._metadata_store.get("chunks", {}))
        return {
            "document_count": len(docs),
            "total_pages": total_pages,
            "total_chunks": total_chunks,
            "vector_backend": self.vector_backend,
            "documents": list(docs.values()),
        }

    def search(
        self,
        query: str,
        top_k: int = 5,
        document_filter: Optional[str] = None,
        subject_filter: Optional[str] = None,
    ) -> SearchKnowledgeBaseOutput:
        """Perform semantic vector search over indexed document chunks."""
        total_chunks = len(self._metadata_store.get("chunks", {}))
        if total_chunks == 0:
            return SearchKnowledgeBaseOutput(
                query=query,
                total_matches=0,
                matches=[],
                knowledge_base_empty=True,
            )

        where: Optional[dict[str, Any]] = None
        clauses: list[dict[str, Any]] = []
        if document_filter:
            clauses.append({"document_name": document_filter})
        if subject_filter:
            clauses.append({"subject": subject_filter})
        if len(clauses) == 1:
            where = clauses[0]
        elif len(clauses) > 1:
            where = {"$and": clauses}

        query_embedding = self.embedding_service.embed_query(query)
        n_results = min(top_k, total_chunks)

        if self._collection is not None:
            try:
                result = self._collection.query(
                    query_embeddings=[query_embedding],
                    n_results=n_results,
                    where=where,
                    include=["documents", "metadatas", "distances"],
                )
                ids = (result.get("ids") or [[]])[0]
                docs = (result.get("documents") or [[]])[0]
                metas = (result.get("metadatas") or [[]])[0]
                dists = (result.get("distances") or [[]])[0]

                matches: list[SearchEvidenceMatch] = []
                for chunk_id, text, meta, dist in zip(ids, docs, metas, dists):
                    score = max(0.0, min(1.0, 1.0 - float(dist)))
                    matches.append(
                        SearchEvidenceMatch(
                            chunk_id=str(chunk_id),
                            document_id=str(meta.get("document_id", "")),
                            document_name=str(meta.get("document_name", "")),
                            page_number=max(1, int(meta.get("page_number", 1))),
                            section_title=str(meta.get("section_title", "")),
                            text=str(text),
                            score=round(score, 4),
                            metadata={
                                "title": meta.get("title", ""),
                                "subject": meta.get("subject", ""),
                                "source_url": meta.get("source_url", ""),
                                "section_id": meta.get("section_id", ""),
                                "untrusted_source": True,
                            },
                        )
                    )
                return SearchKnowledgeBaseOutput(
                    query=query,
                    total_matches=len(matches),
                    matches=matches,
                    knowledge_base_empty=False,
                )
            except Exception as exc:
                logger.warning("ChromaDB query failed (%s); falling back to in-memory cosine search", exc)

        return self._in_memory_search(
            query=query,
            query_embedding=query_embedding,
            top_k=n_results,
            document_filter=document_filter,
            subject_filter=subject_filter,
        )

    def _in_memory_search(
        self,
        query: str,
        query_embedding: list[float],
        top_k: int,
        document_filter: Optional[str] = None,
        subject_filter: Optional[str] = None,
    ) -> SearchKnowledgeBaseOutput:
        """Documented fallback cosine search when ChromaDB is unavailable."""
        chunks = self._metadata_store.get("chunks", {})
        candidates: list[tuple[str, dict[str, Any]]] = []
        for cid, chunk in chunks.items():
            if document_filter and chunk.get("document_name") != document_filter:
                continue
            if subject_filter and chunk.get("subject") != subject_filter:
                continue
            candidates.append((cid, chunk))

        missing_ids = [cid for cid, _ in candidates if cid not in self._memory_vectors]
        if missing_ids:
            vecs = self.embedding_service.embed_documents([chunks[cid]["text"] for cid in missing_ids])
            for cid, vec in zip(missing_ids, vecs):
                self._memory_vectors[cid] = vec

        q_norm = math.sqrt(sum(x * x for x in query_embedding)) or 1.0
        scored: list[tuple[float, str, dict[str, Any]]] = []
        for cid, chunk in candidates:
            vec = self._memory_vectors.get(cid, [])
            if not vec:
                continue
            v_norm = math.sqrt(sum(x * x for x in vec)) or 1.0
            dot = sum(a * b for a, b in zip(query_embedding, vec))
            sim = max(0.0, min(1.0, dot / (q_norm * v_norm)))
            scored.append((sim, cid, chunk))

        scored.sort(key=lambda item: item[0], reverse=True)
        matches = [
            SearchEvidenceMatch(
                chunk_id=cid,
                document_id=str(chunk.get("document_id", "")),
                document_name=str(chunk.get("document_name", "")),
                page_number=max(1, int(chunk.get("page_number", 1))),
                section_title=str(chunk.get("section_title", "")),
                text=str(chunk.get("text", "")),
                score=round(sim, 4),
                metadata={
                    "title": chunk.get("title", ""),
                    "subject": chunk.get("subject", ""),
                    "source_url": chunk.get("source_url", ""),
                    "section_id": chunk.get("section_id", ""),
                    "untrusted_source": True,
                    "vector_backend": "in-memory-fallback",
                },
            )
            for sim, cid, chunk in scored[:top_k]
        ]
        return SearchKnowledgeBaseOutput(
            query=query,
            total_matches=len(matches),
            matches=matches,
            knowledge_base_empty=False,
        )

    def get_document_section(
        self,
        document_id: str,
        page_number: Optional[int] = None,
        section_id: Optional[str] = None,
    ) -> GetDocumentSectionOutput:
        """Retrieve exact document page or section chunks from local index."""
        docs = self._metadata_store.get("documents", {})
        doc_info = docs.get(document_id)
        if doc_info is None:
            # Allow lookup by filename stem or full document_name
            for d in docs.values():
                if d.get("document_name") == document_id:
                    doc_info = d
                    document_id = d["document_id"]
                    break
        if doc_info is None:
            raise KeyError(f"Document not found in knowledge base: {document_id}")

        chunks_map = self._metadata_store.get("chunks", {})
        selected: list[dict[str, Any]] = []
        for cid in doc_info.get("chunk_ids", []):
            chunk = chunks_map.get(cid)
            if not chunk:
                continue
            if page_number is not None and int(chunk.get("page_number", 0)) != page_number:
                continue
            if section_id is not None and chunk.get("section_id") != section_id:
                continue
            selected.append(chunk)

        if not selected and page_number is None and section_id is None:
            # Default to first page if neither page nor section was specified
            selected = [
                chunks_map[cid]
                for cid in doc_info.get("chunk_ids", [])[:4]
                if cid in chunks_map
            ]

        content = "\n\n".join(c["text"] for c in selected)
        return GetDocumentSectionOutput(
            document_id=document_id,
            document_name=doc_info["document_name"],
            page_number=page_number,
            section_id=section_id,
            content=content,
            chunks=selected,
            metadata={
                "title": doc_info.get("title", ""),
                "subject": doc_info.get("subject", ""),
                "source_url": doc_info.get("source_url", ""),
                "page_count": doc_info.get("page_count", 0),
                "untrusted_source": True,
            },
        )
