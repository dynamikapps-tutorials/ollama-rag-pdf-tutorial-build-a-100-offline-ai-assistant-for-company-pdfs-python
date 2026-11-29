import string

import pytest

import ingest_and_chunk
from conftest import run_main
from ingest_and_chunk import chunk_text

TEXT = "".join(string.ascii_letters[i % 52] for i in range(2500))


def test_empty_text_has_no_chunks():
    assert chunk_text("") == []


def test_short_text_is_one_chunk():
    assert chunk_text("hello") == [(0, "hello")]


def test_offsets_step_by_size_minus_overlap():
    chunks = chunk_text(TEXT)
    assert [start for start, _ in chunks] == [0, 800, 1600, 2400]
    assert [len(c) for _, c in chunks] == [1000, 1000, 900, 100]


def test_neighbours_share_exactly_the_overlap():
    chunks = chunk_text(TEXT, chunk_size=1000, overlap=200)
    pairs = list(zip(chunks, chunks[1:]))
    # every full chunk hands its last 200 characters to the next one
    for (_, a), (_, b) in pairs[:2]:
        assert len(a) == 1000 and a[-200:] == b[:200]
    # the tail chunk is shorter than the overlap; it is the end of the one before
    (_, a), (_, b) = pairs[-1]
    assert a.endswith(b) and len(b) == 100


def test_chunks_cover_the_whole_text():
    for start, chunk in chunk_text(TEXT, chunk_size=300, overlap=50):
        assert TEXT[start:start + len(chunk)] == chunk
    rebuilt = "".join(c[:250] for _, c in chunk_text(TEXT, chunk_size=300, overlap=50))
    assert rebuilt == TEXT


def test_overlap_bigger_than_size_still_moves_forward():
    chunks = chunk_text("abcd", chunk_size=2, overlap=5)
    assert [s for s, _ in chunks] == [0, 1, 2, 3]


@pytest.mark.parametrize("size,overlap", [(1000, 200), (500, 100), (100, 0)])
def test_chunk_count_formula(size, overlap):
    step = size - overlap
    expected = -(-len(TEXT) // step)  # ceil
    assert len(chunk_text(TEXT, size, overlap)) == expected


def test_ingest_and_chunk_makes_11_chunks_like_the_video(long_pdf, fake_ollama, monkeypatch, capsys):
    run_main(ingest_and_chunk, monkeypatch, long_pdf)
    out = capsys.readouterr().out
    expected = []
    for page, count in ((1, 3), (2, 4), (3, 4)):
        expected.append(f"Page {page} -> {count} chunks")
        for chunk, offset in ((1, 0), (2, 800), (3, 1600)):
            expected.append(f"   {{'id': 'p{page}-c{chunk}', 'page': {page}, 'chunk': {chunk}, 'offset': {offset}}}")
    expected.append("Total chunks added: 11")
    assert out == "\n".join(expected) + "\n"
    assert len(fake_ollama.embed_calls) == 11
    assert all(model == "mxbai-embed-large" for model, _ in fake_ollama.embed_calls)
    # neighbouring chunks really share 200 characters of page text
    chunks = [text for _, text in fake_ollama.embed_calls]
    assert chunks[0][-200:] == chunks[1][:200]


def test_short_handbook_pages_are_one_chunk_each(handbook, fake_ollama, monkeypatch, capsys):
    run_main(ingest_and_chunk, monkeypatch, handbook)
    assert capsys.readouterr().out.rstrip().endswith("Total chunks added: 3")
