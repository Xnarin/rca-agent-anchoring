"""풀이 기록을 사람이 읽기 좋게 보여 준다. 설계용만 연다 (선택용은 기록을 읽지 않기로 정했다).

    python scripts/show_trace.py runs/w3_smoke/m0-main/r1/re2-ob [케이스 ID]
"""
import json
import sys
from pathlib import Path

from aggregate import jsonl

folder = Path(sys.argv[1])
ds = folder.name if folder.name.startswith("re") else "re2-ob"
allowed = set(((Path("splits") if ds == "re2-ob" else Path("splits") / ds) / "design.txt").read_text().split())
truth = {a["case_id"]: f"{a['service']} / {a['fault']}" for a in jsonl(f"agent_tasks/{ds}.dev.answers.jsonl")}
for path in sorted((folder / "preds.jsonl.trajectories").glob("*.jsonl")):
    case = path.stem
    if case not in allowed or (len(sys.argv) > 2 and case != sys.argv[2]):
        continue
    print(f"=== {folder} {case}  정답: {truth[case]}")
    for r in jsonl(path):
        if r["type"] == "message" and r["content"]:
            print("  생각:", r["content"].replace("\n", " ")[:600])
        elif r["type"] == "tool_call":
            print(f"  {r['seq']}. {r['tool']} {json.dumps(r['args'], ensure_ascii=False)[:400]}" + ("" if r["ok"] else f"  !! {r['error'][:200]}"))
        elif r["type"] == "result":
            print(f"  끝: {r['stop_reason']}, {r['usage']['steps']}턴, ${r['usage']['cost_usd']}")
