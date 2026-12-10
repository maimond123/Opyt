#!/usr/bin/env python3
"""
scripts/search_judged.py — score `search` against a judged query set.

The queries and their judgments name items of one person's library, so they live in that
person's home and never in this repo: `<OPYT_HOME>/evals/search-judged/`

    queries.json      ["batteries grid ERCOT Texas", ...]   real queries, verbatim
    judgments.json    {"<query>": {"<atom_id>": 0 | 1 | 2}}   2 on the subject, 1 partly, 0 not

Each query runs through the real search flow (`local.LocalKB.search`, k = 8) on a store opened
read-only, so the live store can be read while the worker runs. It reports nDCG@8, P@5 and the
relevant hits in the top 8, and how often the `weak_match` notice fires on the queries the
judgments call weak (fewer than 4 of the top 8 relevant, or none squarely on the subject) and on
the rest. Hits with no judgment are scored 0 and written to `unjudged.json` beside the set,
with their description and snippet, for a judge to grade into `judgments.json`.

    python scripts/search_judged.py [--db PATH] [--save run.json]
"""
from __future__ import annotations

import argparse
import json
import math
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from opyt_core.paths import opyt_db, opyt_path  # noqa: E402
from pipeline.retrieval.local import LocalKB  # noqa: E402

K = 8


def ndcg(grades: list[int], judged: list[int], k: int = K) -> float:
    """nDCG@k of `grades` in rank order, against the best order of every judged grade."""
    def dcg(gs):
        return sum(g / math.log2(i + 2) for i, g in enumerate(gs[:k]))
    ideal = dcg(sorted(judged, reverse=True))
    return dcg(grades) / ideal if ideal else 0.0


def weak(grades: list[int]) -> bool:
    """A query the judgments say the library covers poorly."""
    return sum(g >= 1 for g in grades) < 4 or 2 not in grades


def score(runs: dict, judgments: dict) -> dict:
    """Per-query and mean scores of `runs` ({query: {"hits": [id], "notices": [code]}})."""
    rows, fired = [], {"weak": [0, 0], "fine": [0, 0]}
    for q, r in runs.items():
        j = judgments.get(q, {})
        grades = [j.get(i, 0) for i in r["hits"]]
        kind = "weak" if weak(grades) else "fine"
        fired[kind][0] += "weak_match" in r["notices"]
        fired[kind][1] += 1
        rows.append({"query": q, "ndcg": ndcg(grades, list(j.values())),
                     "p5": sum(g >= 1 for g in grades[:5]) / 5,
                     "relevant": sum(g >= 1 for g in grades), "kind": kind,
                     "weak_match": "weak_match" in r["notices"]})
    n = len(rows) or 1
    return {"rows": rows, "ndcg": sum(r["ndcg"] for r in rows) / n,
            "p5": sum(r["p5"] for r in rows) / n, "relevant": sum(r["relevant"] for r in rows),
            "weak_match_fired": fired}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--db", default=str(opyt_db()), help="the store to search (read-only)")
    ap.add_argument("--save", help="write each query's hits and notices to this file")
    args = ap.parse_args()
    here = opyt_path("evals", "search-judged")
    queries = json.loads((here / "queries.json").read_text())
    judgments = json.loads((here / "judgments.json").read_text())

    conn = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    kb = LocalKB(conn, "me", None)
    runs, unjudged = {}, {}
    for q in queries:
        out = kb.search(q, k=K)
        runs[q] = {"hits": [h["atom_id"] for h in out["hits"]],
                   "matched": [len(h["matched"] or []) for h in out["hits"]],
                   "of": out["hits"][0]["of"] if out["hits"] else None,
                   "notices": [n["code"] for n in out["notices"]]}
        new = [{"id": h["atom_id"], "desc": (h["description"] or "")[:300],
                "snip": (h["snippet"] or "")[:700]}
               for h in out["hits"] if h["atom_id"] not in judgments.get(q, {})]
        if new:
            unjudged[q] = new
    conn.close()

    result = score(runs, judgments)
    for r in result["rows"]:
        print(f"{r['ndcg']:.2f}  P@5 {r['p5']:.1f}  rel {r['relevant']}  {r['kind']:4}"
              f"{'  weak_match' if r['weak_match'] else '':12}  {r['query']}")
    fired = result["weak_match_fired"]
    print(f"\n{len(queries)} queries: nDCG@{K} {result['ndcg']:.3f}, P@5 {result['p5']:.3f}, "
          f"{result['relevant']} relevant in the top {K}s")
    print(f"weak_match fired on {fired['weak'][0]} of {fired['weak'][1]} weak queries and "
          f"{fired['fine'][0]} of {fired['fine'][1]} others")
    (here / "unjudged.json").write_text(json.dumps(unjudged, indent=1))
    if unjudged:
        print(f"{sum(len(v) for v in unjudged.values())} hits unjudged (scored 0): "
              f"{here / 'unjudged.json'}")
    if args.save:
        Path(args.save).write_text(json.dumps(runs, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
