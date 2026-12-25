"""평가 뒤 추가 실험: 순위 도구 없이 높은 추론 강도(N1), 거기에 전체 현황 도구까지(N2) 준 Agent를 최종 방식과 비교한다.

    python scripts/no_ranking.py          # 계획과 예상 비용
    python scripts/no_ranking.py --go     # 개발 258문제 × 3회 × 2설정 실행. 멈춰도 다시 돌리면 이어서 한다
    python scripts/no_ranking.py --score  # 채점. API 호출 없음

평가셋 결과를 본 뒤에 정한 탐색적 비교다. 고정한 파일(frozen.sha256)은 고치지 않고 불러 쓴다.
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import week3
from aggregate import DATASETS, jsonl

week3.ARMS |= {"n1": (["--no-ranking"], "high", .006), "n2": (["--no-ranking", *week3.FINAL], "high", .005)}
PAIRS = [("m0hv2-nat", "n2"), ("m0hv2-main", "n2"), ("n2", "n1"), ("n1", "c1"), ("n2", "c1"), ("m0hv2-nat", "n1"), ("m0hv2-main", "n1")]


def jobs():
    return [(a, r, ds, f := week3.split_file(ds, "dev"), len(f.read_text().split()), Path(f"runs/w3/{a}/r{r}/{ds}"))
            for r in (1, 2, 3) for ds in DATASETS for a in ("n1", "n2")]


def go():
    todo = [j for j in jobs() if week3.done(j[5]) < j[4]]
    with ThreadPoolExecutor(3) as pool:
        ok = list(pool.map(week3.run, todo))
    print("모두 끝남" if all(ok) else "끝나지 않은 실행이 있다. 같은 명령을 다시 돌린다")


def score():
    from compare import compare, load
    truth, combo, part = {}, {}, {}
    for ds in DATASETS:
        ids = {s: set(week3.split_file(ds, s).read_text().split()) for s in ("design", "select")}
        for a in jsonl(f"agent_tasks/{ds}.dev.answers.jsonl"):
            k = ds, a["case_id"]
            part[k] = next((s for s in ids if a["case_id"] in ids[s]), None)
            if part[k]:
                truth[k], combo[k] = a["service"], (ds[-2:], a["service"], a["fault"])
    arms = {}
    for arm, n in {"c1": 3, "n1": 3, "n2": 3, "m0hv2-nat": 1, "m0hv2-main": 1}.items():
        arms[arm] = [{k: v for ds in DATASETS for k, v in load(Path(f"runs/w3/{arm}/r{r}/{ds}"), ds).items() if k in truth} for r in range(1, n + 1)]
        assert all(len(rep) == len(truth) for rep in arms[arm]), f"{arm}: 빠진 문제가 있다"
    out = {}
    for name, keys in {"dev": list(truth), "design": [k for k in truth if part[k] == "design"], "select": [k for k in truth if part[k] == "select"]}.items():
        print(f"\n[{name}] {len(keys)}문제")
        out[name] = {"n": len(keys)}
        for arm, reps in arms.items():
            each = [sum(r[k]["ok"] for k in keys) / len(keys) for r in reps]
            mean = lambda f: sum(r[k][f] for r in reps for k in keys) / len(keys) / len(reps)
            out[name][arm] = row = dict(ac1=sum(each) / len(each), each=each, cost=mean("cost"), turns=mean("turns"), overview=mean("overview"))
            print(f"{arm:11} {row['ac1']:.3f}  회차 {[round(e, 3) for e in each]}  ${row['cost']:.4f}  턴 {row['turns']:.1f}  현황 사용 {row['overview']:.2f}")
        for a, b in PAIRS:
            out[name][f"{a} - {b}"] = r = compare(arms[a], arms[b], keys, combo)
            print(f"  {a:11} - {b:3} {r['diff']:+.3f}  [{r['lo']:+.3f}, {r['hi']:+.3f}]  p={r['p']:.4f}")
    print("\n데이터셋별 " + " ".join(f"{a:>11}" for a in arms))
    out["by_dataset"] = {}
    for ds in DATASETS:
        ks = [k for k in truth if k[0] == ds]
        out["by_dataset"][ds] = acc = {a: sum(r[k]["ok"] for r in reps for k in ks) / len(ks) / len(reps) for a, reps in arms.items()}
        print(f"{ds:8} {len(ks):3} " + " ".join(f"{v:11.3f}" for v in acc.values()))
    Path("results/no_ranking.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float), encoding="utf-8")


if __name__ == "__main__":
    if "--score" in sys.argv:
        score()
    else:
        left = {a: sum(j[4] - week3.done(j[5]) for j in jobs() if j[0] == a) for a in ("n1", "n2")}
        for a, n in left.items():
            print(f"{a} {n}문제  약 ${n * week3.ARMS[a][2]:.2f}  {' '.join(week3.ARMS[a][0])} effort=high")
        if "--go" in sys.argv:
            go()
