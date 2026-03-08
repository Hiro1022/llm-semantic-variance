from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List

import httpx
from openai import OpenAI

# ===== Paths =====
ROOT = Path(__file__).resolve().parents[1]
PROMPTS_PATH = ROOT / "prompts" / "prompts_v1.jsonl"
OUT_PATH = ROOT / "data" / "raw_generations.jsonl"

# ===== Main experiment knobs =====
TEMPERATURES = [0.0,0.7, 1.0]
REP = 100
MAX_OUTPUT_TOKENS = 220


# ===== OpenAI only (main experiment) =====
@dataclass(frozen=True)
class VendorModel:
    vendor: str
    model: str

targets = [
    VendorModel("openai", "gpt-4o-mini"),
]

# ===== Utils =====
def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows

def append_jsonl(path: Path, row: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

def backoff_sleep(attempt: int) -> None:
    sec = min(120, 5 * (2 ** attempt))  # 5,10,20,40,80,120 秒
    time.sleep(sec)

def main() -> None:
    prompts = read_jsonl(PROMPTS_PATH)

    # ※全体のタイムアウト（1リクエストあたり）
    client = OpenAI(timeout=httpx.Timeout(60.0, connect=10.0, read=60.0, write=30.0))

    run_id = time.strftime("r%Y%m%d_%H%M%S")

    # 最初にファイルを空にして「混ざり防止」
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text("", encoding="utf-8")

    for t in targets:
        for p in prompts:
            prompt_id = p.get("prompt_id", "UNKNOWN")
            category = p.get("category", "Unknown")
            text = p["text"]

            for temp in TEMPERATURES:
                for j in range(REP):
                    print("calling:", t.model, prompt_id, temp, j)

                    record: Dict[str, Any] = {
                        "model_vendor": t.vendor,
                        "model": t.model,
                        "run_id": run_id,
                        "prompt_id": prompt_id,
                        "category": category,
                        "temperature": float(temp),
                        "rep": int(j),
                        "text": None,
                        "meta": {
                            "prompt_path": str(PROMPTS_PATH),
                            "max_output_tokens": MAX_OUTPUT_TOKENS,
                        },
                    }

                    for attempt in range(6):
                        try:
                            resp = client.responses.create(
                                model=t.model,
                                temperature=float(temp),
                                max_output_tokens=MAX_OUTPUT_TOKENS,
                                input=[{"role": "user", "content": text}],
                            )
                            record["text"] = resp.output_text
                            record["meta"]["response_id"] = getattr(resp, "id", None)
                            break

                        except httpx.TimeoutException as e:
                            record["meta"]["error"] = f"timeout: {repr(e)}"
                            if attempt == 5:
                                break
                            backoff_sleep(attempt)
                            continue

                        except Exception as e:
                            record["meta"]["error"] = repr(e)
                            if attempt == 5:
                                break
                            backoff_sleep(attempt)
                            continue

                    # 1件ずつ追記（途中で止まっても残る）
                    append_jsonl(OUT_PATH, record)

if __name__ == "__main__":
    main()