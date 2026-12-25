"""실행 결과 요약: 정확도, BARO 일치율, 턴·토큰·잘림, 반복 간 답 바뀜.

    python scripts/summarize.py runs/d0_haiku_dev_r1 runs/d0_haiku_dev_r2 ...
    python scripts/summarize.py --ds re3-ob runs/re3-ob/d0_haiku_low_dev_r1 ...
"""
import json
import sys
from collections import defaultdict
from pathlib import Path


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def svc(rank):
    return rank.split("_")[0]  # 서비스 이름에는 '_'가 없다 (ts-auth-service 등도 '-')


args = sys.argv[1:]
ds = "re2-ob"
if args[:1] == ["--ds"]:
    ds, args = args[1], args[2:]
truth = {r["case_id"]: r for r in jsonl(f"agent_tasks/{ds}.dev.answers.jsonl")}
truth_svc = {c: next(v for k, v in r.items() if "service" in k and isinstance(v, str)) for c, r in truth.items()}
baro = {p["case_id"]: svc(p["ranks"][0]) for p in jsonl("runs/baro/dev.jsonl" if ds == "re2-ob" else f"runs/{ds}/baro_dev.jsonl")}
baro_ok = {c: baro[c] == truth_svc[c] for c in truth_svc}

top1_by_case = defaultdict(list)
print(f"{'run':22} AC@1  AC@3  BARO일치 BARO틀림→회복 BARO맞음→망침 턴  최대입력tok 잘림% $/case")
for d in map(Path, args):
    preds = {p["case_id"]: p for p in jsonl(d / "preds.jsonl")}
    calls = jsonl(d / "calls.jsonl")
    top = {c: [svc(r) for r in p["ranks"]] for c, p in preds.items()}
    dedup = {c: list(dict.fromkeys(t)) for c, t in top.items()}
    ac1 = sum(dedup[c][:1] == [truth_svc[c]] for c in dedup) / len(dedup)
    ac3 = sum(truth_svc[c] in dedup[c][:3] for c in dedup) / len(dedup)
    agree = sum(dedup[c][:1] == [baro[c]] for c in dedup) / len(dedup)
    wrong = [c for c in dedup if not baro_ok[c]]
    right = [c for c in dedup if baro_ok[c]]
    rec = sum(dedup[c][:1] == [truth_svc[c]] for c in wrong)
    broke = sum(dedup[c][:1] != [truth_svc[c]] for c in right)
    turns = sum(p["usage"]["steps"] for p in preds.values()) / len(preds)
    max_in = max(c["input_tokens"] for c in calls)
    seen = sum(c["n_tool_results"] for c in calls if c["final_turn"] or not c["tool_calls_out"] or "submit" in c["tool_calls_out"])
    trunc_calls = [c for c in calls]
    # 케이스별 마지막 호출이 그 케이스에서 본 도구 결과 전체를 담고 있다
    last = {}
    for c in calls:
        last[c["case_id"]] = c
    n_res = sum(c["n_tool_results"] for c in last.values())
    n_tr = sum(c["n_truncated_results"] for c in last.values())
    cost = sum(p["usage"]["cost_usd"] or 0 for p in preds.values()) / len(preds)
    for c in dedup:
        top1_by_case[(d.name.rsplit("_r", 1)[0], c)].append(dedup[c][0] if dedup[c] else None)
    print(f"{d.name:22} {ac1:.2f}  {ac3:.2f}  {agree:.2f}     {rec}/{len(wrong)}          {broke}/{len(right)}"
          f"         {turns:.1f} {max_in:8} {100 * n_tr / max(n_res, 1):5.1f} {cost:.4f}")

groups = defaultdict(list)
for (g, c), tops in top1_by_case.items():
    if len(tops) > 1:
        groups[g].append(len(set(tops)) > 1)
for g, flips in groups.items():
    print(f"{g}: 반복 {len(next(t for (gg, _), t in top1_by_case.items() if gg == g))}번 중 1등 답이 바뀐 케이스 "
          f"{sum(flips)}/{len(flips)}")
print(f"BARO 자체: AC@1 {sum(baro_ok.values()) / len(baro_ok):.2f}")
