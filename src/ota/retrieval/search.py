"""Search over the pieces (team plan S3; result format in docs/INTERFACES.md, "Search result").

    python -m ota.retrieval.search "snake bit my ankle" --country MY

Four ways to search, all from the Topic 8 slides, chosen with ``method``:
- ``dense``: meaning search with all-MiniLM-L6-v2.
- ``bm25``: keyword search (``Index.bm25_scores``).
- ``hybrid``: both merged with reciprocal rank fusion (``Index.fused_ranks``).
- ``rerank``: the hybrid results re-scored by a cross-encoder (``Index.rerank_scores``).

E4 compares those four. The assistant uses a fifth, ``steps`` (project log row 100): dense search
that ranks clinical guidelines a little lower and adds the first "First aid steps" piece of the
topic it landed on, because at most 9 of 379 pieces found on ``core_qa`` were steps, so the model
was writing them from memory.

The embeddings of a pieces file are saved in ``data/index/`` and rebuilt when the pieces or
the model change, so a search starts in a second once the index exists. With ``country``
given, the pieces that apply anywhere plus that country's own are searched; without it,
only the pieces that apply anywhere. A method that doesn't produce a score leaves that key
out of ``scores``.

A piece's vector is made from its heading and its text together (``embedding_text``): the
heading says what a piece is about ("Hypothermia: First aid steps") even when its text never
uses the word, and with it IFRC's first-aid steps came top-3 for 27 of 50 topics instead of
12 (30 Oct; project log row 75). An index saved from the text alone is built again.

Mind the model limits for E4's write-up: all-MiniLM reads only the first 256 word-pieces of
a piece and the cross-encoder the first 512, so with 400- and 800-token pieces they see
the start of each piece only.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np

DEFAULT_CHUNKS = Path("data/processed/chunks_400.jsonl")
INDEX_DIR = Path("data/index")
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MAX_WORD_PIECES = 256  # where all-MiniLM stops reading
BATCH_SIZE = 64  # texts embedded at once, so building an index takes little memory, even on the phone
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
METHODS = ("bm25", "dense", "hybrid", "rerank", "steps")
ASSISTANT_METHOD = "steps"  # the one search_manuals uses; a run records it (config.yaml, search_method)
RRF_K = 60  # the constant in reciprocal rank fusion, 1 / (RRF_K + rank)
RERANK_CANDIDATES = 20  # how many hybrid results the cross-encoder re-scores
# The steps search, chosen on the SFT questions and fixed before it ran on the test questions (row 100).
CLINICAL_SOURCES = ("wms_", "who_", "my_snakebite", "np_snakebite")  # guidelines written for clinicians
CLINICAL_PENALTY = 0.08  # taken off a clinical piece's dense score when ranking
STEPS_SOURCE = "ifrc2025"  # the only source with a steps section per topic
STEPS_SECTION = "First aid steps"
PIECE_KEYS = ("chunk_id", "source_id", "title", "section", "char_start", "char_end", "country", "text")
EMBEDDED = "section and text"  # what each vector is made from; a saved index made another way is rebuilt


def embedding_text(piece: dict) -> str:
    """What a piece's vector is made from: its heading, then its text."""
    return f"{piece['section']}. {piece['text']}"


# --------------------------------------------------------------------- models
class Embedder:
    """all-MiniLM (or another sentence-transformers model): texts to unit-length vectors."""

    def __init__(self, name: str = EMBEDDING_MODEL, device: str | None = None):
        from sentence_transformers import SentenceTransformer

        self.name = name
        self.model = SentenceTransformer(name, device=device)

    def encode(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(list(texts), normalize_embeddings=True, batch_size=BATCH_SIZE, show_progress_bar=False,
                                 convert_to_numpy=True).astype(np.float32)


class PlainEmbedder:
    """The same vectors as ``Embedder`` from plain transformers, for the phone: scikit-learn won't build in
    Termux, and sentence-transformers needs it (project log row 102). Mean of the word-pieces, cut at 256 as
    the model's own settings say, then unit length. Eager attention on one thread, because PyTorch 2.15 in
    Termux gave a different vector each run with the default attention on 8 threads. ``BATCH_SIZE`` texts at a
    time, as ``Embedder`` does: all 1,650 pieces in one batch took several GB and Android closed Termux (debug log,
    3 Nov). Used with OTA_EMBEDDER=plain; the name stays the model's, so the laptop's saved index is found."""

    def __init__(self, name: str = EMBEDDING_MODEL):
        import torch
        from transformers import AutoModel, AutoTokenizer

        torch.set_num_threads(1)
        self.torch = torch
        self.name = name
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name, attn_implementation="eager").eval()

    def encode(self, texts: list[str]) -> np.ndarray:
        texts = list(texts)
        return np.concatenate([self._encode_batch(texts[start:start + BATCH_SIZE])
                               for start in range(0, len(texts), BATCH_SIZE)])

    def _encode_batch(self, texts: list[str]) -> np.ndarray:
        batch = self.tokenizer(texts, return_tensors="pt", truncation=True, max_length=MAX_WORD_PIECES,
                               padding=True)
        with self.torch.no_grad():
            words = self.model(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1)
        vectors = self.torch.nn.functional.normalize((words * mask).sum(1) / mask.sum(1))
        return vectors.numpy().astype(np.float32)


class Reranker:
    """A cross-encoder: scores (question, text) pairs, higher is more relevant."""

    def __init__(self, name: str = RERANK_MODEL, device: str | None = None):
        from sentence_transformers import CrossEncoder

        self.name = name
        self.model = CrossEncoder(name, device=device)

    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        return [float(s) for s in self.model.predict(list(pairs), show_progress_bar=False)]


def load_embedder(name: str = EMBEDDING_MODEL) -> Embedder | PlainEmbedder:
    return PlainEmbedder(name) if os.environ.get("OTA_EMBEDDER") == "plain" else Embedder(name)


def load_reranker(name: str = RERANK_MODEL) -> Reranker:
    return Reranker(name)


# --------------------------------------------------------------------- the index
def read_pieces(path: str | Path) -> list[dict]:
    """The pieces in a chunks_<size>.jsonl file."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def _slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", name).strip("-")


def _tokens(text: str) -> list[str]:
    """Lower-cased words and numbers, split on anything else (the SFT decoys' rule)."""
    return re.findall(r"[a-z0-9]+", text.lower())


def topic(piece: dict) -> tuple[str, str] | None:
    """The source and topic of a piece whose heading reads "Topic: part", or None."""
    name, colon, _ = piece["section"].partition(":")
    return (piece["source_id"], name.strip()) if colon else None


class Index:
    """The pieces of one chunks file with their embeddings, and the search over them."""

    def __init__(self, chunks: list[dict], embedder, embeddings: np.ndarray | None = None, reranker=None):
        self.chunks = chunks
        self.embedder = embedder
        self.reranker = reranker
        self.embeddings = embeddings if embeddings is not None else embedder.encode([embedding_text(c) for c in chunks])
        self._bm25 = None
        self._clinical = np.array([c["source_id"].startswith(CLINICAL_SOURCES) for c in chunks], dtype=np.float32)
        self._first_steps: dict[tuple[str, str], int] = {}
        for i, c in enumerate(chunks):
            if c["source_id"] == STEPS_SOURCE and c["section"].endswith(f": {STEPS_SECTION}"):
                self._first_steps.setdefault(topic(c), i)

    @classmethod
    def build(cls, chunks_file: str | Path, embedder, index_dir: str | Path | None = None, reranker=None) -> "Index":
        """The index for a chunks file, from the saved embeddings in ``index_dir`` when they
        match the file and the model, otherwise computed and saved."""
        chunks_file, index_dir = Path(chunks_file), Path(index_dir or INDEX_DIR)
        chunks = read_pieces(chunks_file)
        ids = [c["chunk_id"] for c in chunks]
        digest = hashlib.sha256(chunks_file.read_bytes()).hexdigest()
        stem = f"{chunks_file.stem}__{_slug(embedder.name)}"
        saved, meta = index_dir / f"{stem}.npz", index_dir / f"{stem}.json"
        embeddings = None
        if saved.is_file() and meta.is_file():
            about = json.loads(meta.read_text(encoding="utf-8"))
            with np.load(saved) as data:
                if (about.get("chunks_sha256") == digest and about.get("embedded") == EMBEDDED
                        and list(data["chunk_ids"]) == ids):
                    embeddings = data["embeddings"]
        if embeddings is None:
            embeddings = embedder.encode([embedding_text(c) for c in chunks])
            index_dir.mkdir(parents=True, exist_ok=True)
            np.savez(saved, embeddings=embeddings, chunk_ids=np.array(ids))
            meta.write_text(json.dumps({"chunks_file": str(chunks_file), "chunks_sha256": digest,
                                        "model": embedder.name, "embedded": EMBEDDED, "pieces": len(chunks)}, indent=2),
                            encoding="utf-8")
        return cls(chunks, embedder, embeddings, reranker)

    # ----------------------------------------------------------------- the pieces a search may return
    def candidates(self, country: str | None) -> list[int]:
        """The pieces that apply anywhere, plus the country's own when a country is given."""
        return [i for i, c in enumerate(self.chunks) if c["country"] is None or c["country"] == country]

    # ----------------------------------------------------------------- scoring: the finished example
    def dense_scores(self, question: str) -> np.ndarray:
        """Cosine similarity between the question and every piece (the vectors are unit length)."""
        return self.embeddings @ self.embedder.encode([question])[0]

    # ----------------------------------------------------------------- scoring: S3 (Xavier)
    def bm25_scores(self, question: str) -> np.ndarray:
        """BM25 score for every piece, in the order of ``self.chunks``.

        The keyword method from the Topic 8 slides. The index is built once from each
        piece's section and text, exactly as the SFT generator's decoy search does, and
        kept on ``self`` so repeated searches do not rebuild it.
        """
        if self._bm25 is None:
            from rank_bm25 import BM25Okapi

            self._bm25 = BM25Okapi([_tokens(f"{c['section']} {c['text']}") for c in self.chunks])
        return np.asarray(self._bm25.get_scores(_tokens(question)), dtype=float)

    def fused_ranks(self, *rankings: list[int]) -> list[int]:
        """Reciprocal rank fusion of several rankings, best piece first.

        Each ranking is a list of piece indexes, best first. A piece's fused score is the
        sum over the rankings of 1 / (RRF_K + its rank there), ranks starting at 1; a
        piece missing from a ranking adds nothing. The indexes come back sorted by fused
        score, highest first, with the piece index breaking ties deterministically.
        """
        scores: dict[int, float] = {}
        for ranking in rankings:
            seen: set[int] = set()
            for rank, i in enumerate(ranking, 1):
                if i in seen:  # one ranking counts a piece once
                    continue
                seen.add(i)
                scores[i] = scores.get(i, 0.0) + 1.0 / (RRF_K + rank)
        return sorted(scores, key=lambda i: (-scores[i], i))

    def rerank_scores(self, question: str, pieces: list[dict]) -> list[float]:
        """A cross-encoder score for each piece against the question.

        ``self.reranker.predict`` takes a list of (question, piece text) pairs and gives
        one score per pair; ``load_reranker()`` makes the real one (ms-marco-MiniLM-L-6-v2).
        Return the scores in the order of ``pieces``.
        """
        if self.reranker is None:
            raise RuntimeError("rerank needs a cross-encoder: build the index with reranker=load_reranker()")
        return [float(score) for score in self.reranker.predict([(question, piece["text"]) for piece in pieces])]

    # ----------------------------------------------------------------- the search
    def search(self, question: str, k: int = 3, country: str | None = None, method: str = "dense") -> list[dict]:
        """The top ``k`` pieces for the question, each with its ``scores`` (docs/INTERFACES.md)."""
        if method not in METHODS:
            raise ValueError(f"method must be one of {', '.join(METHODS)}, not {method!r}")
        allowed = self.candidates(country)
        if method == "dense":
            scores = self.dense_scores(question)
            return [self._result(i, dense=scores[i]) for i in sorted(allowed, key=lambda i: -scores[i])[:k]]
        if method == "steps":
            return self._steps_search(question, k, allowed)
        if method == "bm25":
            scores = self.bm25_scores(question)
            return [self._result(i, bm25=scores[i]) for i in sorted(allowed, key=lambda i: -scores[i])[:k]]

        dense, bm25 = self.dense_scores(question), self.bm25_scores(question)
        fused = self.fused_ranks(sorted(allowed, key=lambda i: -bm25[i]), sorted(allowed, key=lambda i: -dense[i]))
        results = [self._result(i, bm25=bm25[i], dense=dense[i], rrf_rank=rank) for rank, i in enumerate(fused, 1)]
        if method == "hybrid":
            return results[:k]
        top = results[:RERANK_CANDIDATES]
        for result, score in zip(top, self.rerank_scores(question, top)):
            result["scores"]["rerank"] = round(float(score), 4)
        return sorted(top, key=lambda r: -r["scores"]["rerank"])[:k]

    def _steps_search(self, question: str, k: int, allowed: list[int]) -> list[dict]:
        """The top ``k`` with clinical pieces ranked lower, plus one steps piece: the first topic among them
        with steps not already shown gives its first. ``dense`` stays the true score, and ``best_dense`` is
        the closest allowed piece's, shown or not, which is what the relevance gate reads."""
        scores = self.dense_scores(question)
        ranking = scores - CLINICAL_PENALTY * self._clinical
        picks = sorted(allowed, key=lambda i: -ranking[i])[:k]
        for found in dict.fromkeys(topic(self.chunks[i]) for i in picks):
            steps = self._first_steps.get(found)
            if steps is not None and steps not in picks:
                picks.append(steps)
                break
        best = max((scores[i] for i in allowed), default=0.0)
        return [self._result(i, dense=scores[i], best_dense=best) for i in picks]

    def _result(self, i: int, **scores) -> dict:
        piece = {key: self.chunks[i][key] for key in PIECE_KEYS}
        piece["scores"] = {name: (int(v) if name == "rrf_rank" else round(float(v), 4)) for name, v in scores.items()}
        return piece


# --------------------------------------------------------------------- the one function the assistant uses
@functools.lru_cache(maxsize=4)
def load_index(chunks_file: str = str(DEFAULT_CHUNKS), model: str = EMBEDDING_MODEL,
               reranker_model: str | None = None) -> Index:
    """The index for a chunks file, built once per process."""
    reranker = load_reranker(reranker_model) if reranker_model else None
    return Index.build(Path(chunks_file), load_embedder(model), INDEX_DIR, reranker=reranker)


def search(question: str, k: int = 3, country: str | None = None, method: str = ASSISTANT_METHOD,
           chunks_file: str | Path = DEFAULT_CHUNKS) -> list[dict]:
    """The top ``k`` pieces for a question (docs/INTERFACES.md, "Search result")."""
    index = load_index(str(chunks_file), EMBEDDING_MODEL, RERANK_MODEL if method == "rerank" else None)
    return index.search(question, k, country, method)


# --------------------------------------------------------------------- the command
def format_results(results: list[dict]) -> str:
    lines = []
    for rank, piece in enumerate(results, 1):
        scores = " ".join(f"{name}={value}" for name, value in piece["scores"].items())
        text = piece["text"].replace("\n", " ")
        lines.append(f"{rank}. {piece['chunk_id']}  [{piece['section']}]  {scores}\n   {text[:160]}{'...' if len(text) > 160 else ''}")
    return "\n".join(lines) if lines else "no pieces found"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Search the pieces.")
    parser.add_argument("question")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--country", default=None, help="two-letter code, e.g. MY")
    parser.add_argument("--method", default=ASSISTANT_METHOD, choices=METHODS)
    parser.add_argument("--chunks", default=str(DEFAULT_CHUNKS), help="the pieces file to search")
    args = parser.parse_args(argv)
    if not Path(args.chunks).is_file():
        print(f"error: {args.chunks} isn't there. Run python -m ota.retrieval.chunk first, or copy the pieces "
              f"from the Drive folder's sources/processed subfolder into data/processed/.")
        return 2
    print(format_results(search(args.question, args.k, args.country, args.method, args.chunks)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
