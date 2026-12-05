from rag.ingest import split_text
from rag.pipeline import Source, build_messages


def test_chunks_cover_text_and_respect_size():
    text = " ".join(f"Sentence number {i} is here." for i in range(300))
    chunks = split_text(text, chunk_size=500, overlap=100)
    assert len(chunks) > 1
    assert all(len(c) <= 500 for c in chunks)
    assert chunks[0].startswith("Sentence number 0")
    assert chunks[-1].endswith("Sentence number 299 is here.")


def test_short_text_is_one_chunk():
    assert split_text("Hello world.", chunk_size=500, overlap=50) == ["Hello world."]


def test_prompt_contains_tagged_context():
    srcs = [Source(tag=1, source="a.pdf", page=3, text="Paris is the capital.", distance=0.1)]
    msgs = build_messages("What is the capital?", srcs)
    assert msgs[0]["role"] == "system"
    assert "[1] (a.pdf, p.3)" in msgs[-1]["content"]
