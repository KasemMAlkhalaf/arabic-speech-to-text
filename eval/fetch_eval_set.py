"""Download the evaluation clips: the held-out test split of Lahgtna
(oddadmix/lahgtna-v3-small), 200 clips per dialect, never used for training.
Only the dialects we score are fetched, through the Hugging Face datasets API.

    python eval/fetch_eval_set.py
"""

import json
import urllib.parse
import urllib.request
from pathlib import Path

DEST = Path(__file__).resolve().parent.parent / "eval-data" / "lahgtna"
API = "https://datasets-server.huggingface.co/filter"
PER_DIALECT = {"sy": 80, "lb": 40, "ps": 40, "eg": 40}  # Syrian first: the demo's main audience


def rows(lang: str, n: int):
    got = 0
    while got < n:
        q = urllib.parse.urlencode({
            "dataset": "oddadmix/lahgtna-v3-small", "config": "default", "split": "test",
            "where": f"\"language\"='{lang}'", "offset": got, "length": min(100, n - got),
        })
        with urllib.request.urlopen(f"{API}?{q}", timeout=60) as r:
            batch = json.load(r)["rows"]
        if not batch:
            return
        for item in batch:
            yield item["row_idx"], item["row"]
        got += len(batch)


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    index = []
    for lang, n in PER_DIALECT.items():
        for idx, row in rows(lang, n):
            src = row["audio"][0]["src"]
            path = DEST / f"{lang}-{idx}.wav"
            if not path.exists():
                urllib.request.urlretrieve(src, path)
            index.append({"file": path.name, "dialect": lang, "text": row["transcript_text"]})
        print(lang, sum(1 for i in index if i["dialect"] == lang), flush=True)
    (DEST / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
