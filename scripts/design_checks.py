"""고치기 전 설계 점검: 이미 있는 Haiku D0 기록만 쓴다. API 호출 없음.

    python scripts/design_checks.py     # 표 + runs/design_checks.json

1) 설계용/선택용이 비슷하게 어려운가   2) 정답이 어느 단계에서 사라지나
3) 같은 Agent를 여러 번 돌리기만 해도 되나   4) 선택용에서 규칙이 장치를 제대로 고를 확률
"""
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from aggregate import DATASETS, cases_of
from conditions import run_dir
from plan_checks import before_after, change_order, dev, load_all
from RCAEval.benchmark.scoring import to_service


def ids(ds, name):
    return (Path("splits") if ds == "re2-ob" else Path("splits") / ds).joinpath(f"{name}.txt").read_text().split()


def order_of(key):
    return key, change_order(*before_after(*key)[1:])


def main():
    out, part, combo = {}, {}, {}
    for ds in DATASETS:
        part |= {(ds, c): p for p in ("design", "select") for c in ids(ds, p)}
        combo |= {(ds, a["case_id"]): (ds[-2:], a["service"], a["fault"]) for a in dev(ds)}
    runs = defaultdict(dict)  # (조건, 케이스) -> 반복 -> 실행
    for (ds, cond, rep), rs in load_all().items():
        top5 = {c: [to_service(s) for s in e["top5"]] for c, e in cases_of(run_dir(ds, cond, rep), ds).items()}
        for c, r in rs.items():
            runs[cond, (ds, c)][rep] = {**r, "top5": top5[c]}
    mean = lambda x: float(np.mean(list(x)))

    print("1) 분할별 D0 정답률 (3회 평균)")
    for p in ("design", "select"):
        for cond in ("자연", "숨김"):
            v = mean(r["ok"] for (cd, k), rr in runs.items() if cd == cond and part[k] == p for r in rr.values())
            out[f"D0 {p} {cond}"] = v
            print(f"   {p:6} {cond} {v:.3f}")

    print("2) 정답이 사라진 단계 (실행 수)")
    for cond in ("자연", "숨김"):
        n = Counter()
        for (cd, _), rr in runs.items():
            for r in rr.values() if cd == cond else ():
                n["정답" if r["ok"] else "① 지정 조회 안 함" if not r["inspected"] else
                  "② 조회했지만 후보 5개에 없음" if r["truth"] not in r["top5"] else "③ 후보에 있지만 1등 아님"] += 1
        out[f"단계 {cond}"] = n
        print("  ", cond, dict(n))

    with ProcessPoolExecutor(5) as pool:
        order = dict(pool.map(order_of, sorted(part), chunksize=4))
    print("3) 같은 Agent를 여러 번 (숨김)")
    keys = [k for c, k in runs if c == "숨김"]
    tops = {k: [runs["숨김", k][r]["top1"] for r in (1, 2, 3)] for k in keys}
    truth = {k: runs["숨김", k][1]["truth"] for k in keys}
    rank = lambda k, s: order[k].index(s) if s in order[k] else 999
    out["재시도"] = {
        "1회": mean(t == truth[k] for k in keys for t in tops[k]),
        "3회 다수결": mean(tops[k].count(truth[k]) >= 2 for k in keys),
        "2회 중 하나라도 맞음 (상한)": mean(truth[k] in tops[k][:2] for k in keys),
        "3회 중 하나라도 맞음 (상한)": mean(truth[k] in tops[k] for k in keys),
        "2회 + 변화량으로 고름": mean(min(tops[k][:2], key=lambda s: rank(k, s)) == truth[k] for k in keys),
        "A2 단독": mean(order[k][0] == truth[k] for k in keys)}
    print("  ", {k: round(v, 3) for k, v in out["재시도"].items()})

    print("4) 선택용에서 '10%p 이상'을 통과할 확률 (조합마다 효과가 다르다고 보고 4,000번 모의)")
    groups = defaultdict(int)
    for k, p in part.items():
        groups[combo[k]] += p == "select"
    sizes, rng = np.array([n for n in groups.values() if n]), np.random.default_rng(20261224)
    for gain in (0, .05, .10, .15, .20, .30):
        # 케이스별 변화(+1/-1/0): 오름 = 효과 + 5%, 내림 = 5%. 조합 안 상관은 베타 분포로 준다 (설계 효과 약 2.5)
        rho = 1.5 / ((sizes ** 2).sum() / sizes.sum() - 1)
        a = 1 / rho - 1
        up = rng.beta((gain + .05) * a, (1 - gain - .05) * a, (4000, len(sizes)))
        down = rng.beta(.05 * a, .95 * a, (4000, len(sizes)))
        diff = (rng.binomial(sizes, up) - rng.binomial(sizes, down)).sum(1) / sizes.sum()
        out[f"통과확률 {gain:.2f}"] = float((diff >= .10).mean())
        print(f"   진짜 효과 {gain:4.0%}: 통과 {(diff >= .10).mean():.2f}, 관찰 폭(95%) {np.percentile(diff, 2.5):+.2f} ~ {np.percentile(diff, 97.5):+.2f}")
    Path("runs/design_checks.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
