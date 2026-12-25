"""3주차 실험군 비교: 정답률, 정답이 사라진 단계, 미끼 지목, 비용, LLM 없는 규칙(A2·A3), 탐정 두 명(M4). API 호출 없음.

    python scripts/compare.py [--root runs/w3] [--split dev|design|select]
    python scripts/compare.py --root runs/w5 --split eval    # 평가셋. 한 번만 쓴다

- 자연 조건의 D0는 1·2주차 기록(3회)을 쓴다.
- 검정 단위는 (시스템, 서비스, 장애) 조합이다. 조합마다 부호를 뒤집는 순열 검정(양측)과 부트스트랩 95% 구간.
- --split select에서는 집계만 본다. 기록은 열지 않는다 (실험설계_3-4주차.md 5절).
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from aggregate import DATASETS, cases_of, jsonl  # noqa: E402
from conditions import rankings, run_dir  # noqa: E402
from context_rca.run import pick_decoys  # noqa: E402
from plan_checks import before_after, change_order, dev, task  # noqa: E402
from ranking_errors import first_scaled  # noqa: E402
from RCAEval.benchmark.scoring import to_service  # noqa: E402

RULES = Path("runs/_rules.jsonl")  # A2의 서비스 순서와 A3의 1등. 원자료에서 한 번만 계산한다
FINAL = "m0hv2"  # 최종 장치: M0-v2 + effort 높음 (기획안 §2.12)
ENDPOINTS = [  # 기획안 §9에 미리 적은 순서. 앞이 실패하면 뒤는 탐색적이다. (이름, a, b, 비열등성 마진. None이면 우월성)
    ("주", f"{FINAL}-main", "d0-main", None), ("보조 1", f"{FINAL}-nat", "d0-nat", .05), ("보조 2", f"{FINAL}-main", "c1", .05),
    ("보조 3", f"{FINAL}-nat", "c1", None), ("보조 4", f"{FINAL}-main", "c2-main", None), ("보조 5", f"{FINAL}-main", "A2", None)]
STAGES = ["정답", "①미조회", "②후보에 없음", "③1등 아님", "미제출"]


def stage(pred, e):
    """정답이 어느 단계에서 사라졌나."""
    if e["service_rank"] == 1:
        return "정답"
    if not pred["ranks"]:
        return "미제출"
    if not e["inspected_root"]:
        return "①미조회"
    return "③1등 아님" if e["service"] in {to_service(s) for s in e["top5"]} else "②후보에 없음"


def load(folder, ds, part="dev"):
    """끝난 케이스만 읽는다. 공식 채점은 개발셋 전체를 기준으로 하므로 돌리지 않은 케이스는 버린다."""
    if not (folder / "preds.jsonl").exists():
        return {}
    preds, out = {p["case_id"]: p for p in jsonl(folder / "preds.jsonl")}, {}
    for case, e in cases_of(folder, ds, part).items():
        if case in preds:
            p = preds[case]
            calls = [r for r in jsonl(folder / "preds.jsonl.trajectories" / f"{case}.jsonl") if r["type"] == "tool_call"]
            same = Counter((c["tool"], json.dumps(c["args"], sort_keys=True)) for c in calls)
            tried = [c["args"]["ranks"][0] for c in calls if c["tool"] == "submit" and c["ok"]]
            out[ds, case] = dict(first_ok=to_service(tried[0].strip().lower()) == e["service"] if len(tried) > 1 else None,
                                 ok=e["service_rank"] == 1, stage=stage(p, e), top1=to_service(p["ranks"][0]) if p["ranks"] else None,
                                 cost=p["usage"]["cost_usd"] or 0, turns=p["usage"]["steps"],
                                 overview=any(c["tool"] == "service_overview" for c in calls),
                                 repeated=sum(n - 1 for n in same.values()))
    return out


def rule_row(job):
    (ds, case), names, cand = job
    order = [s for s in change_order(*before_after(ds, case)[1:]) if s in cand]
    i = first_scaled((ds, case, names))
    return {"key": [ds, case], "order": order, "a3": to_service(names[i]) if i is not None else None}


def rule_rows(ranked, cand):
    have = {tuple(r["key"]): r for r in jsonl(RULES)} if RULES.exists() else {}
    todo = [(k, ranked[k], cand[k]) for k in sorted(ranked) if k not in have]
    if todo:
        with ProcessPoolExecutor(5) as pool, open(RULES, "a", encoding="utf-8") as f:
            for r in pool.map(rule_row, todo, chunksize=4):
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                have[tuple(r["key"])] = r
    return have


def merge(a, b, order):
    """M4: 두 답이 같으면 그 답, 다르면 변화량 규칙(A2)의 순서가 앞선 쪽. 하나가 미제출이면 다른 쪽."""
    where = lambda s: order.index(s) if s in order else len(order)
    return min((s for s in (a, b) if s), key=where, default=None)


def paired(diff, combo, n=10000, seed=20261224):
    """케이스별 차이 -> (평균, p, 95% 구간). 조합 단위 순열 검정과 시스템 층화 부트스트랩."""
    sums, size = defaultdict(float), Counter()
    for k, d in diff.items():
        sums[combo[k]] += d
        size[combo[k]] += 1
    keys = sorted(sums)
    s, m = np.array([sums[c] for c in keys]), np.array([size[c] for c in keys])
    rng = np.random.default_rng(seed)
    flips = np.abs((rng.choice([-1, 1], (n, len(s))) * s).sum(1))
    p = (1 + (flips >= abs(s.sum()) - 1e-9).sum()) / (n + 1)
    pick = np.concatenate([rng.choice(idx, (n, len(idx))) for sys_ in sorted({c[0] for c in keys})
                           for idx in [np.array([i for i, c in enumerate(keys) if c[0] == sys_])]], axis=1)
    lo, hi = np.percentile(s[pick].sum(1) / m[pick].sum(1), [2.5, 97.5])
    return s.sum() / m.sum(), p, lo, hi


def score(reps, keys, vote):
    """케이스별 정답 여부. vote면 3회 다수결, 아니면 실행 평균."""
    out = {}
    for k in keys:
        v = [r[k]["ok"] for r in reps if k in r]
        if len(v) == len(reps):
            out[k] = float(sum(v) >= 2) if vote else sum(v) / len(v)
    return out


def compare(a, b, keys, combo):
    """a - b. 다수결은 둘 다 3회일 때만 쓴다. 1회와 3회 다수결을 비교하면 1회 쪽이 손해를 본다."""
    vote = len(a) == len(b) == 3
    x, y = score(a, keys, vote), score(b, keys, vote)
    diff = {k: x[k] - y[k] for k in x if k in y}
    if not diff:
        return None
    d, p, lo, hi = paired(diff, combo)
    return dict(n=len(diff), diff=d, p=p, lo=lo, hi=hi)


def gate(ac):
    """선택 기준 (기획안 §7.5). ac: 실행 평균 AC@1. 부족한 항목의 목록을 돌려준다. 비면 통과."""
    e = 1e-9
    return [name for name, ok in (
        ("숨김 D0+10", ac["main"] >= ac["d0-main"] + .10 - e), ("자연 D0-5", ac["nat"] >= ac["d0-nat"] - .05 - e),
        ("숨김 C1-5", ac["main"] >= ac["c1"] - .05 - e), ("자연 C1+5", ac["nat"] >= ac["c1"] + .05 - e)) if not ok]


def endpoint_ok(r, margin):
    """우월성: 양측 p < 0.05이고 a가 높음. 비열등성: 95% 구간의 아래쪽 끝이 -마진보다 높음."""
    return r["p"] < .05 and r["diff"] > 0 if margin is None else r["lo"] > -margin


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="runs/w3")
    p.add_argument("--split", default="dev", choices=["dev", "design", "select", "eval"])
    args = p.parse_args()

    part = "eval" if args.split == "eval" else "dev"
    truth, combo = {}, {}
    for ds in DATASETS:
        folder = Path("splits") if ds == "re2-ob" else Path("splits") / ds
        ids = set((folder / f"{args.split}.txt").read_text().split())
        for a in jsonl(f"agent_tasks/{ds}.{part}.answers.jsonl"):
            if a["case_id"] in ids:
                truth[ds, a["case_id"]] = a["service"]
                combo[ds, a["case_id"]] = (ds[-2:], a["service"], a["fault"])
    full = rankings([(*k, "metrics") for k in truth])
    ranked = {k: [r["name"] for r in full[(*k, "metrics")]["ranked"]] for k in truth}
    cand = {k: {to_service(s.lower()) for s in task(*k)["candidate_services"]} for k in truth}
    decoys = {k: pick_decoys(k[1], {to_service(n) for n in ranked[k]} & cand[k], truth[k], 2) for k in truth}
    rules = rule_rows(ranked, cand)

    root = Path(args.root)
    # 자연 조건과 정답 승격의 D0는 개발셋에서만 1·2주차 기록을 쓴다. 평가셋은 root 안에 모두 새로 돌린 것이 있다
    jobs = [] if part == "eval" else [("d0-nat", r, ds, run_dir(ds, "자연", r)) for ds in DATASETS for r in (1, 2, 3)]
    jobs += [] if part == "eval" else [("d0-promo", r, ds, (Path("runs") if ds == "re2-ob" else Path("runs") / ds) / f"promote_haiku_low_dev_r{r}")
             for ds in DATASETS for r in (1, 2, 3)]
    jobs += [(d.parts[-3], int(d.parts[-2][1:]), d.parts[-1], d) for d in sorted(root.glob("*/r*/*")) if d.is_dir()]
    with ThreadPoolExecutor(6) as pool:
        loaded = list(pool.map(lambda j: load(j[3], j[2], part), jobs))
    arms = defaultdict(lambda: defaultdict(dict))
    for (arm, rep, *_), rows in zip(jobs, loaded):
        arms[arm][rep] |= {k: v for k, v in rows.items() if k in truth}
    arms = {a: [v[r] for r in sorted(v) if v[r]] for a, v in arms.items()}
    out = {}

    print(f"[{args.split}] {len(truth)}문제\n{'실험군':10} {'회':>2} {'실행':>5} {'AC@1':>5} | " + " ".join(f"{s:>7}" for s in STAGES)
          + f" | {'미끼지목':>6} {'개요사용':>6} {'같은호출':>6} {'턴':>4} {'$/문제':>7}")
    for arm, reps in arms.items():
        runs = [(k, r) for rep in reps for k, r in rep.items()]
        if not runs:
            continue
        mean = lambda f: sum(f(k, r) for k, r in runs) / len(runs)
        n_hidden = 1 if arm.endswith("-decoy") else 2 if arm.endswith("-main") else 0
        n = Counter(r["stage"] for _, r in runs)
        row = dict(reps=len(reps), runs=len(runs), ac1=mean(lambda k, r: r["ok"]), stages={s: n[s] for s in STAGES},
                   decoy_named=mean(lambda k, r: r["top1"] in decoys[k][:n_hidden]) if n_hidden else None,
                   overview=mean(lambda k, r: r["overview"]), repeated=mean(lambda k, r: r["repeated"]),
                   turns=mean(lambda k, r: r["turns"]), cost=mean(lambda k, r: r["cost"]))
        out[arm] = row
        named = "-" if row["decoy_named"] is None else f"{row['decoy_named']:.2f}"
        print(f"{arm:10} {row['reps']:2} {row['runs']:5} {row['ac1']:5.2f} | " + " ".join(f"{n[s]:7}" for s in STAGES)
              + f" | {named:>6} {row['overview']:6.2f} {row['repeated']:6.2f} {row['turns']:4.1f} {row['cost']:7.4f}")

    rule = lambda f: sum(f(k) == truth[k] for k in truth) / len(truth)
    missing = lambda k, hidden: next((s for s in rules[k]["order"] if s not in
                                      {to_service(n) for n in [x for x in ranked[k] if to_service(x) not in hidden][:20]}),
                                     rules[k]["order"][0])
    out["rules"] = {"A": rule(lambda k: to_service(ranked[k][0])), "A2": rule(lambda k: rules[k]["order"][0]),
                    "A3": rule(lambda k: rules[k]["a3"]),
                    "A2∩누락 주조건": rule(lambda k: missing(k, {truth[k], *decoys[k]})),
                    "A2∩누락 자연": rule(lambda k: missing(k, set()))}
    print("\nLLM 없는 규칙:  " + "  ".join(f"{k} {v:.2f}" for k, v in out["rules"].items()))

    def two(a, b):
        """회차마다 두 답을 합친 정답 여부와 비용."""
        return [{k: dict(ok=merge(x[k]["top1"], y[k]["top1"], rules[k]["order"]) == truth[k], cost=x[k]["cost"] + y[k]["cost"])
                 for k in x if k in y} for x, y in zip(a, b)]

    pairs = {}
    for cond in ("nat", "main"):
        d0 = arms.get(f"d0-{cond}", [])
        if d0 and arms.get("c1"):
            pairs[f"m4-{cond}"] = two(d0, arms["c1"])
        if len(d0) > 1:
            pairs[f"d0x2-{cond}"] = two(d0, d0[1:] + d0[:1])  # 같은 돈을 쓰는 비교 상대
    for name, reps in pairs.items():
        runs = [r for rep in reps for r in rep.values()]
        if runs:
            out[name] = dict(ac1=sum(r["ok"] for r in runs) / len(runs), cost=sum(r["cost"] for r in runs) / len(runs))
            print(f"{name:10} AC@1 {out[name]['ac1']:.2f}  $/문제 {out[name]['cost']:.4f}")

    for arm, reps in arms.items():  # M3: 돌려보내기 전의 첫 답과 마지막 답. 같은 실행 안의 비교라 실행마다의 흔들림이 없다
        asked = [r for rep in reps for r in rep.values() if r["first_ok"] is not None]
        if asked:
            first = [{k: dict(ok=r["ok"] if r["first_ok"] is None else r["first_ok"]) for k, r in rep.items()} for rep in reps]
            r = compare(reps, first, truth, combo)
            out[f"{arm} - 첫 답"] = r | dict(asked=len(asked), fixed=sum(x["ok"] and not x["first_ok"] for x in asked),
                                          broken=sum(x["first_ok"] and not x["ok"] for x in asked))
            print(f"{arm}: 되물은 실행 {len(asked)}, 고침 {out[f'{arm} - 첫 답']['fixed']}, 망침 {out[f'{arm} - 첫 답']['broken']}, "
                  f"첫 답 대비 {r['diff']:+.3f}  [{r['lo']:+.3f}, {r['hi']:+.3f}]  p={r['p']:.4f}")

    print("\nD0와의 차이 (같은 조건, 케이스 짝, C1은 주 조건의 D0와 비교)")
    everything = {**arms, **pairs, "A2": [{k: dict(ok=rules[k]["order"][0] == truth[k]) for k in truth}] * 3}

    def show(a, b, r):
        if r:
            out[f"{a} - {b}"] = r
            print(f"{a:10} - {b:8} {r['diff']:+.3f}  [{r['lo']:+.3f}, {r['hi']:+.3f}]  p={r['p']:.4f}  n={r['n']}")

    for arm, reps in everything.items():
        base = "d0-main" if arm == "c1" else "d0-" + arm.rsplit("-", 1)[-1]
        if arm in (base, "A2") or not everything.get(base) or not reps:
            continue
        show(arm, base, compare(reps, everything[base], truth, combo))

    # effort 높음을 합친 설정(m0h): effort만 높인 C2와 비교하면 M0의 몫, effort 낮은 M0와 비교하면 effort의 몫이다
    for arm in [x for x in arms if x.startswith("m0h")]:
        cond = arm.rsplit("-", 1)[-1]
        for base in (f"c2-{cond}", arm.replace("m0h", "m0")):
            if arms.get(arm) and arms.get(base):
                show(arm, base, compare(arms[arm], arms[base], truth, combo))

    # C1은 순위를 안 보므로 두 조건 모두에서 같은 값이다
    if arms.get("c1"):
        print("\nC1과의 차이")
        for name, reps in everything.items():
            if name != "c1" and not name.endswith(("-decoy", "-promo")) and reps:
                show(name, "c1", compare(reps, arms["c1"], truth, combo))
        if out.get("d0-main") and out.get("d0-nat"):
            print("\n선택 기준 (기획안 §7.5): 실행 평균으로 판정. 고르는 데는 --split select 결과만 쓴다")
            out["gate"] = {}
            for arm in [a[:-5] for a in out if a.endswith("-main") and f"{a[:-5]}-nat" in out and a != "d0-main"]:
                missed = gate({"main": out[f"{arm}-main"]["ac1"], "nat": out[f"{arm}-nat"]["ac1"],
                               **{a: out[a]["ac1"] for a in ("d0-main", "d0-nat", "c1")}})
                out["gate"][arm] = missed
                print(f"{arm:6} {'통과' if not missed else '탈락: ' + ', '.join(missed)}")

    # 미리 정한 판정. 개발셋에서는 예행연습이고, 결론은 --split eval에서만 낸다
    if all(everything.get(x) for _, a, b, _ in ENDPOINTS for x in (a, b)):
        print("\n미리 정한 판정 (기획안 §9)" + ("" if part == "eval" else ": 예행연습. 결론으로 쓰지 않는다"))
        out["endpoints"], confirmed = {}, True
        for name, a, b, margin in ENDPOINTS:
            r = compare(everything[a], everything[b], truth, combo)
            ok = endpoint_ok(r, margin)
            out["endpoints"][name] = r | dict(a=a, b=b, margin=margin, ok=bool(ok), confirmatory=confirmed)
            print(f"{name:5} {a} vs {b}: {'우월성' if margin is None else f'비열등성 {margin:.0%}p'} {'성립' if ok else '실패'}"
                  f"{'' if confirmed else ' (탐색적)'}  {r['diff']:+.3f}  [{r['lo']:+.3f}, {r['hi']:+.3f}]  p={r['p']:.4f}  n={r['n']}")
            confirmed = confirmed and ok
        if part == "eval":  # 같은 (시스템, 서비스, 장애)가 다른 데이터셋의 개발셋에 있는 케이스를 뺀다
            seen = {(ds[-2:], x["service"], x["fault"]) for ds in DATASETS for x in dev(ds)}
            fresh = [k for k in truth if combo[k] not in seen]
            _, a, b, _ = ENDPOINTS[0]
            show(a, f"{b} (겹침 제외)", compare(everything[a], everything[b], fresh, combo))

    names = [a for a in arms if arms[a]]
    print("\n데이터셋별 AC@1\n" + f"{'':8} {'n':>3} " + " ".join(f"{a:>8}" for a in names) + f" {'A2':>8}")
    out["by_dataset"] = {}
    for ds in DATASETS:
        ks = [k for k in truth if k[0] == ds]
        acc = {a: [r[k]["ok"] for r in arms[a] for k in ks if k in r] for a in names}
        acc = {a: sum(v) / len(v) if v else None for a, v in acc.items()} | {"A2": sum(rules[k]["order"][0] == truth[k] for k in ks) / max(len(ks), 1)}
        out["by_dataset"][ds] = dict(n=len(ks), **acc)
        print(f"{ds:8} {len(ks):3} " + " ".join("       -" if v is None else f"{v:8.2f}" for v in acc.values()))
    root.mkdir(parents=True, exist_ok=True)
    (root / f"compare_{args.split}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float), encoding="utf-8")


if __name__ == "__main__":
    assert merge("a", "a", ["b", "a"]) == "a" and merge("a", "b", ["b", "a"]) == "b" and merge(None, "a", []) == "a"
    _d, _p, *_ = paired({i: 1.0 for i in range(40)}, {i: ("x", i) for i in range(40)}, n=500)
    assert _d == 1 and _p < .01 and paired({1: 1.0, 2: -1.0}, {1: ("x", 1), 2: ("x", 2)}, n=500)[1] > .9
    _ac = {"d0-main": .33, "d0-nat": .9, "c1": .88}
    assert gate({**_ac, "main": .83, "nat": .93}) == [] and gate({**_ac, "main": .5, "nat": .92}) == ["숨김 C1-5", "자연 C1+5"]
    _one, _maj = [{1: {"ok": True}}], [{1: {"ok": o}} for o in (True, True, False)]
    assert abs(compare(_one, _maj, [1], {1: ("x", 1)})["diff"] - 1 / 3) < 1e-9 and compare(_maj, _maj, [1], {1: ("x", 1)})["diff"] == 0
    assert endpoint_ok(dict(p=.01, diff=.1, lo=.02), None) and not endpoint_ok(dict(p=.01, diff=-.1, lo=-.2), None)
    assert endpoint_ok(dict(p=.9, diff=0, lo=-.04), .05) and not endpoint_ok(dict(p=.9, diff=0, lo=-.06), .05)
    main()
