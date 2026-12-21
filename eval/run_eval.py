"""Runs the golden set against the gateway and fails if the pass rate drops below the threshold.

Usage: python eval/run_eval.py --url http://localhost:8000 --key $KEY [--golden eval/golden.yaml]
"""

import argparse
import json
import re
import sys
import time

import httpx
import yaml


def extract_json(text: str):
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def check(expect: dict, answer: str) -> bool:
    if "regex" in expect and not re.search(expect["regex"], answer):
        return False
    if "contains_any" in expect and not any(
        w.lower() in answer.lower() for w in expect["contains_any"]
    ):
        return False
    if "not_contains" in expect and any(w in answer for w in expect["not_contains"]):
        return False
    if "json_keys" in expect:
        obj = extract_json(answer)
        if not isinstance(obj, dict) or not all(k in obj for k in expect["json_keys"]):
            return False
    return not ("max_words" in expect and len(answer.split()) > expect["max_words"])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--key", required=True)
    parser.add_argument("--golden", default="eval/golden.yaml")
    args = parser.parse_args()

    with open(args.golden, encoding="utf-8") as fh:
        golden = yaml.safe_load(fh)
    results = []
    with httpx.Client(base_url=args.url, timeout=180) as http:
        for case in golden["cases"]:
            messages = []
            if case.get("system"):
                messages.append({"role": "system", "content": case["system"]})
            messages.append({"role": "user", "content": case["prompt"]})
            start = time.perf_counter()
            resp = http.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {args.key}"},
                json={"model": golden["model"], "messages": messages, "temperature": 0},
            )
            latency = time.perf_counter() - start
            answer = (
                resp.json()["choices"][0]["message"]["content"] if resp.status_code == 200 else ""
            )
            ok = resp.status_code == 200 and check(case["expect"], answer)
            results.append(
                {
                    "id": case["id"],
                    "pass": ok,
                    "latency_s": round(latency, 2),
                    "answer": answer[:120],
                }
            )

    passed = sum(r["pass"] for r in results)
    rate = passed / len(results)
    for r in results:
        status = "PASS" if r["pass"] else "FAIL"
        print(f"{status}  {r['id']:<16} {r['latency_s']:>6}s  {r['answer']!r}")
    print(f"\npass rate {rate:.0%} ({passed}/{len(results)}), threshold {golden['threshold']:.0%}")
    with open("eval-report.json", "w", encoding="utf-8") as fh:
        json.dump({"pass_rate": rate, "results": results}, fh, indent=2)
    return 0 if rate >= golden["threshold"] else 1


if __name__ == "__main__":
    sys.exit(main())
