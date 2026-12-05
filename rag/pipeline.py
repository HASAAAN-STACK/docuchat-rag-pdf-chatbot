"""Retrieval-augmented generation: retrieve the most relevant chunks, build a
grounded prompt and answer with page-level citations."""

from __future__ import annotations

from dataclasses import dataclass, field

SYSTEM_PROMPT = """You are a precise assistant that answers questions using ONLY the context excerpts provided.
Rules:
- Cite every fact with its excerpt tag, e.g. [1] or [2][3].
- If the context does not contain the answer, say: "I couldn't find that in the uploaded documents." Do not guess.
- When the question names a specific condition (dataset, language pair, model size, year), use only figures stated for exactly that condition.
- Prefer numbers stated in sentences over numbers in flattened tables, where columns can be ambiguous.
- Be concise. Use bullet points for lists.
"""


@dataclass
class Source:
    tag: int
    source: str
    page: int
    text: str
    distance: float


@dataclass
class Answer:
    text: str
    sources: list[Source] = field(default_factory=list)


def retrieve(collection, embedder, question: str, k: int = 5) -> list[Source]:
    qvec = embedder.embed([question])[0]
    res = collection.query(query_embeddings=[qvec], n_results=k)
    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    dists = res.get("distances", [[]])[0] or [0.0] * len(docs)
    return [
        Source(tag=i + 1, source=m.get("source", "?"), page=int(m.get("page", 0)), text=d, distance=float(dist))
        for i, (d, m, dist) in enumerate(zip(docs, metas, dists))
    ]


def build_messages(question: str, sources: list[Source], history: list[dict] | None = None) -> list[dict]:
    context = "\n\n".join(f"[{s.tag}] ({s.source}, p.{s.page})\n{s.text}" for s in sources)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for turn in (history or [])[-6:]:  # short memory keeps follow-up questions working
        messages.append({"role": turn["role"], "content": turn["content"]})
    messages.append({"role": "user", "content": f"Context excerpts:\n{context}\n\nQuestion: {question}"})
    return messages


def answer(question: str, collection, embedder, chat, k: int = 5, history: list[dict] | None = None) -> Answer:
    sources = retrieve(collection, embedder, question, k)
    if not sources:
        return Answer(text="No documents are indexed yet. Upload a PDF first.")
    text = chat.complete(build_messages(question, sources, history))
    return Answer(text=text, sources=sources)
