from __future__ import annotations
from pathlib import Path
from utils import read_jsonl, write_jsonl, tok_truncate

ROOT = Path(__file__).resolve().parents[1]
IN_PATH = ROOT / "data" / "raw_generations.jsonl"
OUT_PATH = ROOT / "data" / "truncated_generations.jsonl"
MAX_TOKENS = 150

def main():
    rows = read_jsonl(IN_PATH)
    out = []
    for r in rows:
        r2 = dict(r)
        r2["text_trunc"] = tok_truncate(r["text"], MAX_TOKENS)
        out.append(r2)
    write_jsonl(OUT_PATH, out)

if __name__ == "__main__":
    main()