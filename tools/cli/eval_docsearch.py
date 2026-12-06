"""tools/cli/eval_docsearch.py - how well the document search finds the passage that answers a question.

    .venv/bin/python tools/cli/eval_docsearch.py [--dir docs] [--questions local/eval-docsearch/questions.json]

Indexes DIR in a temporary database (the user's local/doc-index.sqlite is not touched) and asks every question three
ways: BM25 alone, by meaning alone (EmbeddingGemma 2, when its model is there) and as /index's search does it (meaning,
BM25 merged in for exact terms).  A question counts as found when one of the first K passages is in an answer's file
and contains its phrase.  The questions (local/eval-docsearch/questions.json) are Italian, written with other words than
the mostly English docs/, each tied to a phrase of the passage that answers it, so they survive edits elsewhere.
"""
import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import doc_index as D  # noqa: E402
from serve import embed  # noqa: E402


def found(rows, answers, k):
    for r in rows[:k]:
        for a in answers:
            if r["path"].endswith(a["file"]) and a["contains"] in r["text"]:
                return True
    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "docs"))
    ap.add_argument("--questions", default=str(ROOT / "local/eval-docsearch/questions.json"))
    a = ap.parse_args()
    qs = json.load(open(a.questions, encoding="utf-8"))
    missing = [q["question"] for q in qs if not any(a2["contains"] in (ROOT / a2["file"]).read_text(errors="replace")
                                                     for a2 in q["answers"] if (ROOT / a2["file"]).is_file())]
    if missing:
        print(f"{len(missing)} questions whose answer phrase is no longer in the docs (left out):")
        for m in missing:
            print("  " + m)
        qs = [q for q in qs if q["question"] not in missing]
    idx = D.Index(Path(tempfile.mkdtemp()) / "eval.sqlite")
    if embed.available():
        idx.embedder = embed.Embedder()
    t = time.time()
    r = idx.add(Path(a.dir))
    print(f"indexed {r['files']} files of {a.dir} in {time.time() - t:.1f} s "
          f"({'with' if idx.embedder else 'without'} EmbeddingGemma 2)")
    ways = {"BM25": lambda q: idx.bm25(q, 10)}
    if idx.embedder:
        ways["meaning"] = lambda q: idx.dense(q, 10)
        ways["/index search"] = lambda q: idx.search(q, 10)
    print(f"\n{len(qs)} questions | first 1 | first 5 | first 10")
    for name, fn in ways.items():
        rows = [fn(q["question"]) for q in qs]
        print(f"{name:14} | " + " | ".join(f"{sum(found(r, q['answers'], k) for r, q in zip(rows, qs))}/{len(qs)}"
                                           for k in (1, 5, 10)))
    if idx.embedder:
        idx.embedder.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
