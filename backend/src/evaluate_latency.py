"""Measure the actual deployed Modal SSE endpoint without changing it."""
import argparse
import json
import os
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
from dotenv import load_dotenv

from evaluation_tasks import debugging_tasks

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "data/results/latency_results.json"
DEFAULT_ENDPOINT = "https://moizishere-droid--codementor-llm-generate-endpoint.modal.run"


def measure(session, endpoint, task, max_tokens):
    start = time.perf_counter()
    first = None
    chunks = []
    done = False
    error = None
    try:
        with session.post(endpoint, json={"prompt": task["prompt"], "max_new_tokens": max_tokens, "stream": True},
                          stream=True, timeout=(15, 180)) as response:
            response.raise_for_status()
            for line in response.iter_lines(chunk_size=1):
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    done = True
                    break
                event = json.loads(payload)
                if "error" in event:
                    error = str(event["error"])
                    break
                chunk = event.get("token", "")
                if chunk.strip() and first is None:
                    first = time.perf_counter() - start
                chunks.append(chunk)
    except (requests.RequestException, ValueError, TypeError) as exc:
        error = str(exc)
    answer = "".join(chunks)
    return dict(task_id=task["id"], response=answer, success=done and bool(answer.strip()) and error is None,
                error=error or (None if done and answer.strip() else "Incomplete or empty stream"),
                time_to_first_text_s=first, total_s=time.perf_counter() - start,
                output_characters=len(answer), text_chunks=len(chunks))


def summarize(rows):
    successful = [r for r in rows if r["success"]]
    lengths = [r["total_s"] for r in successful]
    first = [r["time_to_first_text_s"] for r in successful if r["time_to_first_text_s"] is not None]
    return dict(attempted=len(rows), successful=len(successful),
                under_4_seconds=sum(value < 4 for value in lengths),
                under_10_seconds=sum(value < 10 for value in lengths),
                mean_s=statistics.mean(lengths) if lengths else None,
                median_s=statistics.median(lengths) if lengths else None,
                min_s=min(lengths) if lengths else None, max_s=max(lengths) if lengths else None,
                mean_first_text_s=statistics.mean(first) if first else None,
                median_first_text_s=statistics.median(first) if first else None)


def main():
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default=os.getenv("MODAL_ENDPOINT", DEFAULT_ENDPOINT))
    parser.add_argument("--idle-seconds", type=int, default=0,
                        help="Optional idle wait before first request; does not prove scale-to-zero.")
    parser.add_argument("--max-tokens", type=int, default=512)
    args = parser.parse_args()
    tasks = debugging_tasks()
    if not 1 <= args.max_tokens <= 1024 or args.idle_seconds < 0:
        parser.error("max-tokens must be 1–1024 and idle-seconds must be nonnegative")
    result = dict(started_at=datetime.now(timezone.utc).isoformat(), max_new_tokens=args.max_tokens,
                  expected_warm_requests=len(tasks), idle_seconds=args.idle_seconds,
                  scope="Direct Modal SSE endpoint, sequential client HTTP timings; container identity unavailable.",
                  first_request=None, warm_sequence=[], warm_summary=None)

    def save():
        OUTPUT.write_text(json.dumps(result, indent=2), encoding="utf-8")

    if args.idle_seconds:
        time.sleep(args.idle_seconds)
    with requests.Session() as session:
        warmup = dict(id="warmup", prompt="Write a complete Python function that doubles an integer.")
        result["first_request"] = measure(session, args.endpoint, warmup, args.max_tokens)
        save()
        if not result["first_request"]["success"]:
            result["status"] = "initial_request_failed"
            save()
            print("Initial request failed; no warm timings available:", result["first_request"]["error"])
            return 1
        for task in tasks:
            row = measure(session, args.endpoint, task, args.max_tokens)
            result["warm_sequence"].append(row)
            result["warm_summary"] = summarize(result["warm_sequence"])
            save()
            print(task["id"], row["success"], round(row["total_s"], 3), flush=True)
    result["status"] = "completed"
    save()
    print(json.dumps(result["warm_summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
