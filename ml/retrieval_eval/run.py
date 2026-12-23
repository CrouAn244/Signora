"""Đo tra cứu trên queries.jsonl: python -m ml.retrieval_eval.run --model-dir DIR [--split dev].

--tune quét ngưỡng, chỉ chạy được trên dev. Ngưỡng dùng cho test là hằng số trong service.py.
Đặt SIGNORA_DATABASE_URL (đã seed vector) để đo thêm độ trễ qua pgvector thật.
"""

import argparse
import ctypes
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ml.retrieval_eval.models import MODELS
from signora.contracts.lookup import LookupRequest, LookupResponse
from signora.retrieval.catalog import Catalog, read_inventory
from signora.retrieval.embedding import Encoder
from signora.retrieval.lexical import Bm25Index, Dictionary
from signora.retrieval.service import (
    BM25_MIN_SCORE,
    SEMANTIC_MIN_SCORE,
    HybridLookup,
    SemanticIndex,
)
from signora.retrieval.store import PgVectorIndex
from signora.retrieval.text import tokenize, unaccented

HERE = Path(__file__).parent
INVENTORY = HERE.parents[1] / "manifests" / "viesign" / "inventory.csv"
Ranking = list[tuple[int, float]]


@dataclass(frozen=True, slots=True)
class Query:
    id: str
    split: str
    category: str
    text: str
    concept: list[str]  # nhãn nguồn chấp nhận được cho cả truy vấn
    direct: list[dict[str, str]]  # đoạn phải khớp trực tiếp
    unsupported: list[str]  # đoạn phải báo chưa hỗ trợ


def load_queries(split: str) -> tuple[list[Query], str]:
    data = (HERE / "queries.jsonl").read_bytes().replace(b"\r\n", b"\n")
    rows = [Query(**json.loads(line)) for line in data.decode().splitlines()]
    return [row for row in rows if row.split == split], hashlib.sha256(data).hexdigest()


class MemoryIndex:
    """Cùng phép cosine với pgvector, dùng để chấm model không seed vào DB."""

    def __init__(self, catalog: Catalog, encoder: Encoder) -> None:
        self._encoder = encoder
        self._vectors = encoder.passages([label.label_vi for label in catalog.labels])
        self.cache: dict[str, NDArray[np.float32]] | None = None  # chỉ bật khi quét ngưỡng

    def _queries(self, texts: Sequence[str]) -> NDArray[np.float32]:
        if self.cache is None:
            return self._encoder.queries(texts)
        for text in texts:
            if text not in self.cache:
                self.cache[text] = self._encoder.queries([text])[0]
        return np.stack([self.cache[text] for text in texts])

    def search(self, texts: Sequence[str], limit: int) -> list[Ranking]:
        scores = self._queries(texts) @ self._vectors.T
        order = np.argsort(-scores, axis=1, kind="stable")[:, :limit]
        return [
            [(int(i), float(row[i])) for i in top] for row, top in zip(scores, order, strict=True)
        ]


def rank_of(ranking: Ranking, accepted: set[int]) -> int | None:
    return next((n for n, (i, _) in enumerate(ranking, 1) if i in accepted), None)


def ratio(hits: int, total: int) -> str:
    return f"{hits}/{total}" + (f" ({100 * hits / total:.0f}%)" if total else "")


def score_retriever(
    queries: list[Query], ids: dict[str, int], search: Callable[[str], Ranking], minimum: float
) -> dict[str, Any]:
    """Coi cả truy vấn là một khái niệm. Hạng tính trước ngưỡng; phần 'sau ngưỡng' mới từ chối."""
    concept = [q for q in queries if q.concept]
    ood = [q for q in queries if q.category == "ood"]
    top1 = recall = kept = 0
    for query in concept:
        ranking = search(query.text)
        accepted = {ids[label] for label in query.concept}
        rank = rank_of(ranking, accepted)
        top1 += rank == 1
        recall += rank is not None and rank <= 5
        kept += (rank_of([r for r in ranking if r[1] >= minimum], accepted) or 99) <= 5
    rejected = sum(all(score < minimum for _, score in search(q.text)) for q in ood)
    return {
        "top1": ratio(top1, len(concept)),
        "recall@5": ratio(recall, len(concept)),
        "recall@5 sau ngưỡng": ratio(kept, len(concept)),
        "từ chối ngoài miền": ratio(rejected, len(ood)),
    }


def judge(
    query: Query, response: LookupResponse, ids: dict[str, int], names: dict[str, int]
) -> Any:
    """(khớp trực tiếp đúng, thừa, đoạn chưa hỗ trợ đúng, hạng ứng viên, số ứng viên)."""
    direct = {(m.text, m.label_vi) for m in response.matches if not m.needs_confirmation}
    wanted = {(d["text"], d["label"].replace("_", " ")) for d in query.direct}
    missing = [False] * len(query.text)
    for part in response.unsupported_parts:
        missing[part.start : part.end] = [True] * (part.end - part.start)
    reported = 0
    for text in query.unsupported:
        start = query.text.index(text)
        letters = [i for i in range(start, start + len(text)) if query.text[i].isalnum()]
        reported += all(missing[i] for i in letters)
    accepted = {ids[label] for label in query.concept}
    shown = [names[m.label_vi] for m in response.matches]
    rank = next((n for n, i in enumerate(shown, 1) if i in accepted), None)
    candidates = sum(m.needs_confirmation for m in response.matches)
    return len(direct & wanted), len(direct - wanted), reported, rank, candidates


def score_service(
    queries: list[Query], service: HybridLookup, ids: dict[str, int]
) -> dict[str, Any]:
    names = {label.label_vi: label.label_id for label in service.catalog.labels}
    total: dict[str, int] = defaultdict(int)
    by_category: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    failures = []
    for query in queries:
        response = service.lookup(LookupRequest(text=query.text))
        found, extra, reported, rank, candidates = judge(query, response, ids, names)
        if query.concept:
            good = rank is not None and rank <= 5
            total["concept"] += 1
            total["top1"] += rank == 1
            total["recall5"] += good
        else:
            good = found == len(query.direct) and reported == len(query.unsupported)
            if query.category == "ood":
                good = good and candidates == 0
                total["ood"] += 1
                total["rejected"] += candidates == 0
            else:
                good = good and extra == 0
                total["direct"] += len(query.direct)
                total["found"] += found
                total["extra"] += extra
            total["parts"] += len(query.unsupported)
            total["reported"] += reported
        by_category[query.category][0] += good
        by_category[query.category][1] += 1
        if not good:
            shown = [
                f"{m.text}→{m.label_vi} {m.match_type} {m.score:.2f}" for m in response.matches
            ]
            failures.append(f"{query.id} [{query.category}] {query.text!r}: {shown[:6]}")
    return {
        "khái niệm top1": ratio(total["top1"], total["concept"]),
        "khái niệm recall@5": ratio(total["recall5"], total["concept"]),
        "từ chối ngoài miền": ratio(total["rejected"], total["ood"]),
        "đoạn khớp trực tiếp": ratio(total["found"], total["direct"]),
        "khớp trực tiếp thừa": total["extra"],
        "đoạn chưa hỗ trợ được báo": ratio(total["reported"], total["parts"]),
        "theo nhóm": {k: f"{good}/{size}" for k, (good, size) in by_category.items()},
        "chưa đạt": failures,
    }


def tune(
    queries: list[Query], catalog: Catalog, semantic: SemanticIndex, ids: dict[str, int]
) -> list[tuple[float, ...]]:
    """Mục tiêu: trung bình của recall@5 khái niệm và tỷ lệ từ chối ngoài miền."""
    names = {label.label_vi: label.label_id for label in catalog.labels}
    concept = [q for q in queries if q.concept]
    ood = [q for q in queries if q.category == "ood"]
    rows = []
    for lexical in np.arange(0.4, 0.86, 0.05):
        for minimum in [*np.arange(0.4, 0.8, 0.05), *np.arange(0.8, 0.96, 0.005), 1.1]:
            service = HybridLookup(
                catalog,
                semantic=semantic,
                bm25_min_score=float(lexical),
                semantic_min_score=float(minimum),
            )
            ranks = []
            for query in concept:
                response = service.lookup(LookupRequest(text=query.text))
                ranks.append(judge(query, response, ids, names)[3] or 99)
            quiet = [not service.lookup(LookupRequest(text=q.text)).matches for q in ood]
            recall, top1 = np.mean([r <= 5 for r in ranks]), np.mean([r == 1 for r in ranks])
            goal = (recall + np.mean(quiet)) / 2
            rows.append(
                tuple(
                    round(float(v), 3)
                    for v in (goal, top1, recall, np.mean(quiet), lexical, minimum)
                )
            )
    return sorted(rows, reverse=True)


def latency(call: Callable[[str], object], texts: list[str]) -> str:
    call(texts[0])
    times = []
    for _ in range(3):
        for text in texts:
            started = time.perf_counter()
            call(text)
            times.append((time.perf_counter() - started) * 1000)
    return f"p50 {np.percentile(times, 50):.1f} ms, p95 {np.percentile(times, 95):.1f} ms"


def memory_mb() -> tuple[float, float]:
    """(working set, đỉnh) của tiến trình trên Windows; nơi khác trả nan."""
    if sys.platform != "win32":
        return float("nan"), float("nan")

    class Counters(ctypes.Structure):
        _fields_ = (
            ("cb", ctypes.c_ulong),
            ("faults", ctypes.c_ulong),
            *((name, ctypes.c_size_t) for name in ("peak", "working", *"abcdef")),
        )

    counters = Counters(cb=ctypes.sizeof(Counters))
    process = ctypes.c_void_p(-1)
    ctypes.windll.psapi.GetProcessMemoryInfo(process, ctypes.byref(counters), counters.cb)
    return counters.working / 2**20, counters.peak / 2**20


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--model", choices=sorted(MODELS), default="e5-small")
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--semantic-min", type=float, default=SEMANTIC_MIN_SCORE)
    parser.add_argument("--tune", action="store_true")
    args = parser.parse_args()
    if args.tune and args.split != "dev":
        parser.error("chỉ được chỉnh ngưỡng trên dev")
    queries, digest = load_queries(args.split)
    catalog = read_inventory(INVENTORY.read_bytes())
    ids = {label.source: label.label_id for label in catalog.labels}
    dictionary = Dictionary([label.label_vi for label in catalog.labels])
    bm25 = Bm25Index(dictionary.keys)
    before = memory_mb()[0]
    started = time.perf_counter()
    encoder = Encoder(MODELS[args.model], args.model_dir)
    load_seconds = time.perf_counter() - started
    semantic = MemoryIndex(catalog, encoder)
    after, peak = memory_mb()

    def exact(text: str) -> Ranking:
        tokens = tokenize(text)
        size, labels = dictionary.exact(tokens, 0)
        return [(i, 1.0) for i in labels] if size == len(tokens) else []

    def lexical(text: str) -> Ranking:
        words = [t.text for t in tokenize(text)]
        return bm25.search(words, 5, plain=all(map(unaccented, words)))

    def dense(text: str) -> Ranking:
        return semantic.search([" ".join(t.text for t in tokenize(text))], 5)[0]

    if args.tune:
        semantic.cache = {}
        print("mục tiêu, top1, recall@5, từ chối, ngưỡng bm25, ngưỡng ngữ nghĩa")
        for row in tune(queries, catalog, semantic, ids)[:25]:
            print(row)
        return
    service = HybridLookup(catalog, semantic=semantic, semantic_min_score=args.semantic_min)
    texts = [q.text for q in queries]
    report: dict[str, Any] = {
        "split": args.split,
        "số truy vấn": len(queries),
        "queries_sha256": digest,
        "catalog_version": catalog.version,
        "model": MODELS[args.model].key,
        "ngưỡng": {"bm25": BM25_MIN_SCORE, "ngữ nghĩa": args.semantic_min},
        "exact": score_retriever(queries, ids, exact, 1.0),
        "bm25": score_retriever(queries, ids, lexical, BM25_MIN_SCORE),
        "embedding": score_retriever(queries, ids, dense, args.semantic_min),
        "không embedding": score_service(queries, HybridLookup(catalog), ids),
        "đầy đủ": score_service(queries, service, ids),
        "độ trễ": {
            "exact": latency(exact, texts),
            "bm25": latency(lexical, texts),
            "embedding (RAM)": latency(dense, texts),
            "dịch vụ (RAM)": latency(lambda t: service.lookup(LookupRequest(text=t)), texts),
        },
        "bộ nhớ MB": {
            "trước nạp model": round(before),
            "sau nạp + mã hoá nhãn": round(after),
            "đỉnh": round(peak),
        },
        "nạp model giây": round(load_seconds, 1),
    }
    if url := os.environ.get("SIGNORA_DATABASE_URL"):
        index = PgVectorIndex(url, catalog, encoder)
        real = HybridLookup(catalog, semantic=index)
        report["độ trễ"]["dịch vụ (pgvector)"] = latency(
            lambda t: real.lookup(LookupRequest(text=t)), texts
        )
        index.close()
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
