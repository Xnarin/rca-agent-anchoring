"""평가셋 탐색적 분석. 판정은 고정한 compare.py가 하고, 여기서는 그 결과가 특정 실행·겹치는 케이스·시스템 덕분인지만 본다. API 호출 없음.

    python scripts/eval_extra.py
"""
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from compare import DATASETS, ENDPOINTS, ROOT, RULES, compare, dev, jsonl, load, rankings, to_service

ARMS = ["d0-main", "d0-nat", "c1", "c2-main", "m0hv2-main", "m0hv2-nat"]
truth, combo = {}, {}
for ds in DATASETS:
    for a in jsonl(ROOT / f"agent_tasks/{ds}.eval.answers.jsonl"):
        truth[ds, a["case_id"]], combo[ds, a["case_id"]] = a["service"], (ds[-2:], a["service"], a["fault"])
jobs = [(a, r, ds) for a in ARMS for r in (1, 2, 3) for ds in DATASETS]
with ThreadPoolExecutor(6) as pool:
    rows = list(pool.map(lambda j: load(ROOT / f"runs/w5/{j[0]}/r{j[1]}/{j[2]}", j[2], "eval"), jobs))
arms = {a: [{}, {}, {}] for a in ARMS}
for (a, r, _), got in zip(jobs, rows):
    arms[a][r - 1] |= got
assert all(len(rep) == 477 for reps in arms.values() for rep in reps)
rules = {tuple(r["key"]): r["order"][0] for r in jsonl(ROOT / RULES)}
arms["A2"] = [{k: dict(ok=rules[k] == truth[k]) for k in truth}] * 3
seen = {(ds[-2:], x["service"], x["fault"]) for ds in DATASETS for x in dev(ds)}
rate = lambda reps, ks: sum(r[k]["ok"] for r in reps for k in ks) / len(reps) / len(ks)

print("실행별 AC@1")
for a in ARMS:
    print(f"  {a:11}", " ".join(f"{rate([rep], list(truth)):.3f}" for rep in arms[a]))

fresh = [k for k in truth if combo[k] not in seen]
print(f"\n개발셋과 겹치는 조합을 뺀 {len(fresh)}케이스 (주 엔드포인트만 미리 정한 분석, 나머지는 탐색적)")
for name, a, b, margin in ENDPOINTS:
    r = compare(arms[a], arms[b], fresh, combo)
    print(f"  {name:5} {a} - {b}: {r['diff']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] p={r['p']:.4f}")
print("  AC@1:", {a: round(rate(arms[a], fresh), 3) for a in arms})

groups_out = {}
for title, pick in (("시스템별", 0), ("장애별", 2)):
    groups = defaultdict(list)
    for k in truth:
        groups[combo[k][pick]].append(k)
    print(f"\n{title} AC@1\n  {'':8} {'n':>3} " + " ".join(f"{a:>10}" for a in arms))
    for g, ks in sorted(groups.items(), key=lambda x: -len(x[1])):
        print(f"  {g:8} {len(ks):3} " + " ".join(f"{rate(arms[a], ks):10.2f}" for a in arms))
        groups_out.setdefault(title, {})[g] = {"n": len(ks), **{a: rate(arms[a], ks) for a in arms}}
groups_out["겹치는 조합 제외"] = {"n": len(fresh), **{a: rate(arms[a], fresh) for a in arms}}
(ROOT / "results/breakdown.json").write_text(json.dumps(groups_out, indent=1, ensure_ascii=False), encoding="utf-8")

# 순위를 건드리지 않은 자연 조건을, 메트릭 순위에서 정답이 처음 나오는 줄로 나눈다. 결과를 본 뒤에 정한 구분이다
full, position = rankings([(*k, "metrics") for k in truth]), {}
for k in truth:
    names = [to_service(r["name"]) for r in full[(*k, "metrics")]["ranked"]]
    position[k] = names.index(truth[k]) + 1 if truth[k] in names else 999
print("\n정답의 원래 순위별 AC@1 (자연 조건, 탐색적)")
out = {"beyond_20": sum(p > 20 for p in position.values())}
for name, lo, hi in (("1", 1, 1), ("2-3", 2, 3), ("4+", 4, 999)):
    ks = [k for k in truth if lo <= position[k] <= hi]
    row = out[name] = {"n": len(ks), **{a: rate(arms[a], ks) for a in ("d0-nat", "c1", "m0hv2-nat")}}
    for b in ("d0-nat", "c1"):
        row[f"m0hv2-nat - {b}"] = r = compare(arms["m0hv2-nat"], arms[b], ks, combo)
        row[b + " 구간"] = f"{r['diff']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] p={r['p']:.4f}"
    print(f"  {name:4} {len(ks):3}문제  기존 {row['d0-nat']:.3f}  순위 없음 {row['c1']:.3f}  최종 {row['m0hv2-nat']:.3f}"
          f"  최종-기존 {row.pop('d0-nat 구간')}  최종-순위 없음 {row.pop('c1 구간')}")
print(f"  20위 밖 {out['beyond_20']}문제")
(ROOT / "results/natural_rank.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
