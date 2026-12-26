"""Agent가 무엇을 조회했는지 풀이 기록에서 센다. README와 연구 보고서의 조회 수, 호출 시점, 오답 분해가 여기서 나온다. API 호출 없음.

    python scripts/behavior.py        # 결과는 results/behavior.json
"""
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from statistics import mean

from RCAEval.agent import trajectory

from compare import DATASETS, ROOT, jsonl, pick_decoys, to_service

EVAL = ["d0-main", "d0-nat", "c1", "c2-main", "m0hv2-main", "m0hv2-nat"]
DEV = ["m0v2-main", "m0hv2-main", "m0v2-nat", "m0hv2-nat"]  # 추론 강도만 다른 두 쌍
STEPS = ["m0v1-main", "m0v2-main", "m0hv2-main"]


def read(job):
    root, arm, rep, ds, shown = job
    folder = ROOT / root / arm / f"r{rep}" / ds
    if not folder.exists():
        return []
    part = "eval" if root.endswith("w5") else "dev"
    truth = {a["case_id"]: a["service"] for a in jsonl(ROOT / f"agent_tasks/{ds}.{part}.answers.jsonl")}
    scored = {e["case_id"]: e for e in jsonl(folder / "eval_cases.jsonl")}
    turns = {}
    for c in jsonl(folder / "calls.jsonl"):
        turns.setdefault(c["case_id"], []).append((c["turn"], c["tool_calls_out"]))
    out = []
    for p in jsonl(folder / "preds.jsonl"):
        case = p["case_id"]
        calls = [c for c in trajectory.load_calls(str(folder / "preds.jsonl"), p) or [] if c["tool"] != "submit"]
        named = [(c.get("args") or {}).get("service") or (c.get("args") or {}).get("name") for c in calls]
        asked = {to_service(str(v).lower()) for v in named if v}
        first = lambda tool: next((t for t, tools in sorted(turns[case]) if tool in tools), None)
        overview, metric = first("service_overview"), first("get_metric")
        row = dict(case=(ds, case), ok=scored[case]["service_rank"] == 1, seen=bool(scored[case]["inspected_root"]),
                   metrics=sum(c["tool"] == "get_metric" for c in calls), services=len(asked),
                   overview="안 부름" if overview is None else "앞" if metric is None or overview < metric
                   else "같은 차례" if overview == metric else "뒤")
        if arm.endswith("main") and case in shown:
            hidden = set(pick_decoys(case, set(shown[case]), truth[case], 2))
            left = set(shown[case]) - hidden - {truth[case]}
            row |= dict(truth=truth[case] in asked, hidden=(len(hidden & asked), len(hidden)), left=(len(left & asked), len(left)))
        out.append(row)
    return out


def summary(rows):
    share = lambda key: sum(r[key][0] for r in rows) / sum(r[key][1] for r in rows)
    out = dict(runs=len(rows), ac1=mean(r["ok"] for r in rows), metric_calls=mean(r["metrics"] for r in rows),
               services=mean(r["services"] for r in rows), saw_truth=mean(r["seen"] for r in rows),
               wrong_unseen=sum(not r["ok"] and not r["seen"] for r in rows), wrong_seen=sum(not r["ok"] and r["seen"] for r in rows),
               overview=dict(Counter(r["overview"] for r in rows)))
    if all("hidden" in r for r in rows):
        out |= dict(asked_hidden_truth=mean(r["truth"] for r in rows), asked_hidden_innocent=share("hidden"), asked_still_ranked=share("left"))
    return out


if __name__ == "__main__":
    shown = {}
    for r in jsonl(ROOT / "runs/_rankings.jsonl"):
        if r["result"].get("ranked"):
            shown.setdefault(r["key"][0], {}).setdefault(r["key"][1], set()).update(to_service(x["name"]) for x in r["result"]["ranked"])
    jobs = [("runs/w5", a, r, ds, shown[ds]) for a in EVAL for r in (1, 2, 3) for ds in DATASETS]
    jobs += [("runs/w3", a, 1, ds, shown[ds]) for a in dict.fromkeys(DEV + STEPS) for ds in DATASETS]
    got = {}
    with ThreadPoolExecutor(8) as pool:
        for (root, arm, *_), rows in zip(jobs, pool.map(read, jobs)):
            got.setdefault((root[-2:], arm), []).extend(rows)
    design = {(ds, c) for ds in DATASETS for c in (ROOT / "splits" / ("" if ds == "re2-ob" else ds) / "design.txt").read_text().split()}
    out = {"eval_477x3": {a: summary(got["w5", a]) for a in EVAL}, "dev_258x1": {a: summary(got["w3", a]) for a in DEV},
           "design_82x1": {a: summary([r for r in got["w3", a] if r["case"] in design]) for a in STEPS}}
    assert all(v["runs"] == 1431 for v in out["eval_477x3"].values()) and all(v["runs"] == 258 for v in out["dev_258x1"].values())
    assert all(v["runs"] == 82 for v in out["design_82x1"].values())
    for part, arms in out.items():
        print(part)
        for a, v in arms.items():
            print(f"  {a:11}", {k: round(x, 3) if isinstance(x, float) else x for k, x in v.items()})
    (ROOT / "results/behavior.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
