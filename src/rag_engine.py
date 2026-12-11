"""ChromaDB safety standards RAG engine with pdfplumber ingestion, RBAC filtering, MMR, and citations."""

from __future__ import annotations

import hashlib
import re
import time
from typing import Any, Callable

import chromadb
import numpy as np
import pandas as pd
import pdfplumber

from src.config import (
    CHROMA_DIR,
    DATA_DIR,
    OPENAI_MODEL,
    ROLE_PERMISSIONS,
    STANDARDS_DIR,
    has_valid_openai_key,
)
from src.database import log_genai_event

COLLECTION_NAME = "safety_standards_rag"


class LocalDeterministicEmbeddingFunction:
    """Fast deterministic 384-dim embedding function with optional SentenceTransformer backend."""

    def __init__(self, use_st: bool = False):
        self._st = None
        if use_st:
            try:
                from sentence_transformers import SentenceTransformer

                self._st = SentenceTransformer("all-MiniLM-L6-v2")
            except Exception:
                self._st = None

    def name(self) -> str:
        return "safety_local_embedding_v1"

    def _embed_text(self, text: str) -> list[float]:
        vec = np.zeros(384, dtype=np.float32)
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        if not tokens:
            vec[0] = 1.0
            return vec.tolist()
        for idx, tok in enumerate(tokens):
            # Unigram + bigram hashing for strong lexical-semantic recall
            h1 = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16) % 384
            vec[h1] += 1.5
            if idx + 1 < len(tokens):
                bg = f"{tok}_{tokens[idx + 1]}"
                h2 = int(hashlib.md5(bg.encode("utf-8")).hexdigest(), 16) % 384
                vec[h2] += 1.0
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec.tolist()

    def __call__(self, input: list[str]) -> list[list[float]]:
        if self._st is not None:
            return self._st.encode(input, normalize_embeddings=True).tolist()
        return [self._embed_text(t) for t in input]

    def embed_query(self, input: list[str] | str) -> list[list[float]]:
        texts = [input] if isinstance(input, str) else list(input)
        return self.__call__(texts)

    def embed_documents(self, input: list[str]) -> list[list[float]]:
        return self.__call__(list(input))


_EMBED_FN = LocalDeterministicEmbeddingFunction(use_st=False)


def execute_with_chroma_retry(fn: Callable[[], Any], max_retries: int = 4, base_delay: float = 0.25) -> Any:
    """Retry ChromaDB operations gracefully if DB file is temporarily locked."""
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            return fn()
        except Exception as exc:
            last_err = exc
            if "lock" in str(exc).lower() and attempt < max_retries - 1:
                time.sleep(base_delay * (2**attempt))
                continue
            raise
    if last_err:
        raise last_err


def _get_collection():
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=_EMBED_FN,
        metadata={"hnsw:space": "cosine"},
    )


def ingest_safety_standards(force: bool = False) -> int:
    """Parse 20+ safety standard PDFs using pdfplumber and store chunks + RBAC metadata in ChromaDB."""
    col = execute_with_chroma_retry(_get_collection)
    if not force and col.count() >= 20:
        return col.count()

    if force and col.count() > 0:
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        client.delete_collection(COLLECTION_NAME)
        col = _get_collection()

    std_meta_df = pd.read_csv(DATA_DIR / "safety_standards.csv")
    meta_by_file = {}
    for _, row in std_meta_df.iterrows():
        meta_by_file.setdefault(row["filename"], []).append(row.to_dict())

    ids: list[str] = []
    docs: list[str] = []
    metas: list[dict[str, Any]] = []

    for pdf_path in sorted(STANDARDS_DIR.glob("*.pdf")):
        full_text = ""
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                txt = page.extract_text() or ""
                full_text += txt + "\n"

        # Split by Clause / Section headings so each clause is an exact citable chunk
        chunks = re.split(r"(?=(?:Clause\s+[0-9A-Za-z\.\(\)-]+|SOP-\d+\s+Section|Confidential Clause))", full_text)
        chunks = [c.strip() for c in chunks if len(c.strip()) > 60]
        if not chunks:
            chunks = [full_text.strip()]

        file_metas = meta_by_file.get(pdf_path.name, [])
        base_meta = file_metas[0] if file_metas else {
            "standard": pdf_path.stem,
            "clause_id": "General",
            "section": pdf_path.stem,
            "category": "Safety Standard",
            "jurisdiction": "Plant-Internal",
            "access_level": "public",
            "area_id": "ALL",
        }

        for idx, chunk in enumerate(chunks):
            clause_match = re.search(r"(?:Clause|Section|Confidential Clause)\s+([0-9A-Za-z\.\(\)-]+)", chunk)
            clause_id = clause_match.group(1) if clause_match else (
                file_metas[idx]["clause_id"] if idx < len(file_metas) else str(base_meta["clause_id"])
            )
            doc_id = f"{pdf_path.stem}__c{idx}"
            ids.append(doc_id)
            docs.append(chunk)
            metas.append(
                {
                    "standard": str(base_meta["standard"]),
                    "clause_id": str(clause_id),
                    "section": str(base_meta["section"]),
                    "category": str(base_meta["category"]),
                    "jurisdiction": str(base_meta["jurisdiction"]),
                    "access_level": str(base_meta["access_level"]),
                    "area_id": str(base_meta["area_id"]),
                    "filename": pdf_path.name,
                }
            )

    if ids:
        execute_with_chroma_retry(lambda: col.upsert(ids=ids, documents=docs, metadatas=metas))
    return len(ids)


def _mmr_select(query_vec: np.ndarray, doc_vecs: np.ndarray, k: int = 4, lambda_mult: float = 0.65) -> list[int]:
    """Select k diverse relevant indices via Maximal Marginal Relevance."""
    if len(doc_vecs) <= k:
        return list(range(len(doc_vecs)))
    q_sims = doc_vecs @ query_vec
    selected: list[int] = [int(np.argmax(q_sims))]
    candidates = [i for i in range(len(doc_vecs)) if i != selected[0]]

    while len(selected) < k and candidates:
        best_idx = candidates[0]
        best_score = -1e9
        for cid in candidates:
            rel = float(q_sims[cid])
            div = max(float(doc_vecs[cid] @ doc_vecs[sid]) for sid in selected)
            mmr = lambda_mult * rel - (1.0 - lambda_mult) * div
            if mmr > best_score:
                best_score = mmr
                best_idx = cid
        selected.append(best_idx)
        candidates.remove(best_idx)
    return selected


def retrieve_with_rbac_mmr(query: str, role: str = "Worker", user_area_id: str = "AREA-001", k: int = 4) -> list[dict[str, Any]]:
    """Retrieve safety standard clauses filtered by role RBAC and re-ranked via MMR."""
    ingest_safety_standards(force=False)
    col = execute_with_chroma_retry(_get_collection)
    allowed_levels = ROLE_PERMISSIONS.get(role, ROLE_PERMISSIONS["Worker"])["rag_access"]

    # Build ChromaDB RBAC metadata filter
    where_filter: dict[str, Any] = {"access_level": {"$in": allowed_levels}}

    raw = execute_with_chroma_retry(
        lambda: col.query(
            query_texts=[query],
            n_results=14,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )
    )
    docs = raw.get("documents", [[]])[0]
    metas = raw.get("metadatas", [[]])[0]
    dists = raw.get("distances", [[]])[0]

    if not docs:
        return []

    # Worker area-level SOP restriction
    filtered = []
    for doc, meta, dist in zip(docs, metas, dists):
        if role == "Worker" and meta.get("access_level") == "area_sop":
            if meta.get("area_id") not in ("ALL", user_area_id):
                continue
        filtered.append((doc, meta, float(dist)))

    if not filtered:
        return []

    q_vec = np.array(_EMBED_FN([query])[0], dtype=np.float32)
    d_vecs = np.array(_EMBED_FN([f[0] for f in filtered]), dtype=np.float32)

    # Combine cosine similarity with lexical keyword overlap for precision
    q_tokens = set(re.findall(r"[a-z0-9]+", query.lower())) - {"what", "is", "the", "are", "for", "and", "how", "when", "who", "in", "to", "of", "a", "an", "on"}
    selected_idxs = _mmr_select(q_vec, d_vecs, k=min(k, len(filtered)), lambda_mult=0.65)

    results = []
    for idx in selected_idxs:
        doc, meta, dist = filtered[idx]
        d_tokens = set(re.findall(r"[a-z0-9]+", doc.lower()))
        overlap = len(q_tokens & d_tokens) / max(1, len(q_tokens))
        sim = float(d_vecs[idx] @ q_vec)
        combined_score = 0.55 * sim + 0.45 * overlap
        results.append(
            {
                "text": doc,
                "standard": meta["standard"],
                "clause_id": meta["clause_id"],
                "section": meta["section"],
                "access_level": meta["access_level"],
                "citation": f"[{meta['standard']}, Clause {meta['clause_id']}]",
                "relevance_score": round(combined_score, 4),
            }
        )
    results.sort(key=lambda r: r["relevance_score"], reverse=True)
    return results


def answer_safety_question(query: str, role: str = "Worker", user_area_id: str = "AREA-001") -> dict[str, Any]:
    """Answer safety question strictly grounded in retrieved ChromaDB clauses with citations."""
    t0 = time.perf_counter()
    retrieved = retrieve_with_rbac_mmr(query, role=role, user_area_id=user_area_id, k=4)

    if not retrieved or retrieved[0]["relevance_score"] < 0.22:
        ans = "I_DONT_KNOW — No matching safety standard or SOP clause was found within your authorized context."
        latency = (time.perf_counter() - t0) * 1000
        log_genai_event("RAG_QA", role, "grounded-retriever", latency, "OUT_OF_CONTEXT", query, ans)
        return {
            "answer": ans,
            "citations": [],
            "retrieved_chunks": retrieved,
            "grounded": True,
            "provider": "grounded-guardrail",
        }

    context_block = "\n\n".join(
        f"Source {r['citation']}:\n{r['text']}" for r in retrieved
    )
    prompt = (
        "You are a safety compliance assistant. Answer ONLY using the context below. "
        "Cite sources as [Standard, Clause]. If not in context, say I_DONT_KNOW. "
        "Do NOT provide legal advice beyond the retrieved content.\n\n"
        f"Context:\n{context_block}\n\nQuestion: {query}"
    )

    provider = "grounded-extractive-fallback"
    answer_text = ""

    if has_valid_openai_key():
        try:
            from langchain_openai import ChatOpenAI

            llm = ChatOpenAI(model=OPENAI_MODEL, temperature=0.2, max_retries=2, timeout=20)
            resp = llm.invoke(prompt)
            answer_text = str(resp.content).strip()
            provider = f"openai:{OPENAI_MODEL}"
        except Exception:
            answer_text = ""

    if not answer_text:
        # Grounded extractive synthesis from top matching clauses with exact citations
        top_chunks = [r for r in retrieved if r["relevance_score"] >= 0.20][:3]
        if not top_chunks:
            answer_text = "I_DONT_KNOW — Insufficient relevant context in authorized safety standards."
        else:
            bullets = []
            for ch in top_chunks:
                # Extract clean sentences from chunk body
                body = re.sub(r"\s+", " ", ch["text"]).strip()
                sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", body) if len(s.strip()) > 25]
                excerpt = " ".join(sentences[:2]) if sentences else body[:240]
                bullets.append(f"- {excerpt} {ch['citation']}")
            answer_text = "Based on the applicable safety standards and plant SOPs:\n" + "\n".join(bullets)

    citations = [r["citation"] for r in retrieved if r["relevance_score"] >= 0.20]
    latency = (time.perf_counter() - t0) * 1000
    log_genai_event("RAG_QA", role, provider, latency, "SUCCESS", query, answer_text)

    return {
        "answer": answer_text,
        "citations": citations,
        "retrieved_chunks": retrieved,
        "grounded": True,
        "provider": provider,
    }

