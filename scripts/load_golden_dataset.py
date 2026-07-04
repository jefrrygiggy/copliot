#!/usr/bin/env python3
"""Load golden dataset into evaluation system."""

import json
import sys

import httpx


def load_golden_dataset(token: str):
    """Load golden dataset into the evaluation system."""
    dataset_path = "tests/evaluation/datasets/golden_dataset.jsonl"

    with open(dataset_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    base_url = "http://localhost:8001/api/v1"
    headers = {"Authorization": f"Bearer {token}"}

    success_count = 0
    failed_count = 0

    print(f"Loading {len(lines)} evaluation cases...")

    with httpx.Client(timeout=30.0) as client:
        for i, line in enumerate(lines, 1):
            try:
                case = json.loads(line)
                response = client.post(
                    f"{base_url}/evaluation/datasets",
                    json={
                        "question": case["question"],
                        "ground_truth": case["ground_truth"],
                        "expected_documents": case.get("expected_documents", []),
                    },
                    headers=headers,
                )

                if response.status_code == 200:
                    success_count += 1
                    print(f"  [{i:02d}] ✅ {case['question'][:40]}...")
                else:
                    failed_count += 1
                    print(f"  [{i:02d}] ❌ {case['question'][:40]}... - {response.text[:50]}")

            except Exception as e:
                failed_count += 1
                print(f"  [{i:02d}] ❌ Error: {e}")

    print(f"\n📊 Load Results:")
    print(f"   Success: {success_count}")
    print(f"   Failed:  {failed_count}")
    print(f"   Total:   {len(lines)}")

    return success_count, failed_count


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python scripts/load_golden_dataset.py <token>")
        sys.exit(1)

    token = sys.argv[1]
    load_golden_dataset(token)