from __future__ import annotations
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Union
import tiktoken

ENC = tiktoken.get_encoding("cl100k_base")
PathLike = Union[str, Path]

def tok_truncate(text: str, max_tokens: int = 150) -> str:
    ids = ENC.encode(text)
    ids = ids[:max_tokens]
    return ENC.decode(ids)

def read_jsonl(path: PathLike) -> List[Dict[str, Any]]:
    p = Path(path)
    out: List[Dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out

def write_jsonl(path: PathLike, rows: Iterable[Dict[str, Any]]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")