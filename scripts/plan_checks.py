"""3주차 설계를 정하기 위한 점검. API를 쓰지 않고 2주차 실행 기록과 원자료만 읽는다.

    python scripts/plan_checks.py fast       # 1, 2, 5
    python scripts/plan_checks.py unseen     # 3 (로그·트레이스를 다시 읽어 느리다)
    python scripts/plan_checks.py overview   # 4
    python scripts/plan_checks.py rules      # 6, 7

네 부분은 서로 독립이라 동시에 돌려도 된다. 결과는 runs/plan_checks_<부분>.json.

1) 찍기 기준선: 순위에 없는 서비스 중 하나를 고르면 몇 %나 맞나 (정답만 숨김 / 미끼 k개도 숨김)
2) 근거 있는 정답: 맞혔고, 정답 서비스를 실제로 조회한 비율
3) 미조회 판정 점검: 서비스를 지정하지 않은 호출로 정답을 이미 본 실행이 있나
4) 서비스 개요표: 순위 없이 전체 서비스를 한 번에 보여 줄 수 있나 (글자 수, 정답의 변화가 보이는가)
5) 통계: 같은 (서비스, 장애) 조합의 케이스는 서로 독립이 아니다. 평가셋에서의 신뢰구간과 검정력
6) LLM 없는 규칙: 변화량 규칙(A2)과, 순위에 없는 서비스 안에서만 A2로 고르는 규칙이 조건마다 몇 %나 맞나
7) 개발셋과 같은 (시스템, 서비스, 장애)가 다른 데이터셋의 평가셋에 있나
"""
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from aggregate import DATASETS, jsonl, mcnemar  # noqa: E402
from conditions import load, rankings  # noqa: E402
from context_rca.run import pick_decoys  # noqa: E402
from RCAEval.agent import toolkit  # noqa: E402
from RCAEval.benchmark.scoring import to_service  # noqa: E402

DECOYS = (0, 1, 2, 3, 4)


def dev(ds):
    return jsonl(f"agent_tasks/{ds}.dev.answers.jsonl")


def task(ds, case):
    return json.loads(Path(f"agent_tasks/{ds}/cases/{case}/task.json").read_text(encoding="utf-8"))


def change_order(b, a, sd):
    """기준선 A2의 고정된 식: |후 평균 - 전 평균| / (전 표준편차 + 0.05 |전 평균|)이 큰 지표 순으로 세운 서비스."""
    z = ((a - b).abs() / (sd + 0.05 * b.abs() + 1e-9)).sort_values(ascending=False)
    return list(dict.fromkeys(to_service(c) for c in z.index))


def before_after(ds, case):
    kit = toolkit.CaseToolkit(f"agent_tasks/{ds}/cases/{case}")
    data = kit.standard_metrics()
    after = data["time"] >= kit.inject_time
    cols = [c for c in data.columns if c != "time"]
    b, a = data.loc[~after, cols].mean(), data.loc[after, cols].mean()
    return cols, b, a, data.loc[~after, cols].std().fillna(0)


def overview(key):
    """서비스 개요표: 이름순, 지표마다 장애 전 평균과 후 평균. 순위도 점수도 없다."""
    ds, case, truth = key
    cols, b, a, sd = before_after(ds, case)
    rows = defaultdict(dict)
    for c in sorted(cols):
        s, _, ind = c.partition("_")
        rows[s][ind] = [float(f"{b[c]:.3g}"), float(f"{a[c]:.3g}")]
    # 정보가 있는지만 본다: 단순 규칙(A2)으로 서비스를 세웠을 때 정답이 몇 등인가
    order = change_order(b, a, sd)
    return key, len(json.dumps(rows)), len(cols), order.index(truth) + 1 if truth in order else None


def saw_truth_unscoped(job):
    """서비스를 지정하지 않은 trace_summary / search_logs / call_graph 결과에 정답 이름이 있었나 (다시 실행해 확인)."""
    ds, case, truth, calls = job
    kit = toolkit.CaseToolkit(f"agent_tasks/{ds}/cases/{case}")
    seen = set()
    for tool, args in calls:
        r = toolkit.cap(kit.call(tool, args))
        names = [x.get("service") for x in r.get("rows", []) + r.get("groups", [])]
        names += [x[k] for x in r.get("edges", []) for k in ("caller", "callee")]
        if truth in {to_service(str(n).lower()) for n in names}:
            seen.add(tool)
    return ds, case, sorted(seen)


def cluster_stats(values, clusters):
    """설계 효과 = 조합 단위 분산 / 독립 가정 분산."""
    x = np.array(values, float)
    r = x - x.mean()
    sums = defaultdict(float)
    for v, c in zip(r, clusters):
        sums[c] += v
    return sum(v * v for v in sums.values()) / max((r * r).sum(), 1e-12)


def truths():
    return {(ds, a["case_id"]): a["service"] for ds in DATASETS for a in dev(ds)}


def load_all():
    return {(ds, cond, r): load(ds, cond, r) for ds in DATASETS for cond in ("자연", "숨김") for r in (1, 2, 3)}


def save(part, out):
    Path(f"runs/plan_checks_{part}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")


def unseen():
    out, runs = {}, load_all()
    print("3) 숨김 오답 중 '정답 서비스 미조회' 실행에서, 서비스를 지정하지 않은 호출")
    jobs, n_unseen, n_unscoped = [], 0, 0
    for (ds, cond, _), rs in runs.items():
        for case, x in rs.items():
            if cond != "숨김" or x["ok"] or x["inspected"]:
                continue
            n_unseen += 1
            calls = [(c["tool"], c["args"] or {}) for c in x["calls"] if c["ok"] and
                     c["tool"] in ("trace_summary", "search_logs", "call_graph") and not (c["args"] or {}).get("service")]
            if calls:
                n_unscoped += 1
                jobs.append((ds, case, x["truth"], calls))
    with ProcessPoolExecutor(5) as pool:
        saw = list(pool.map(saw_truth_unscoped, sorted(jobs, key=lambda j: j[:2])))
    by_tool = defaultdict(int)
    for *_, tools in saw:
        for t in tools:
            by_tool[t] += 1
    stronger = sum(any(t != "call_graph" for t in tools) for *_, tools in saw)
    out["unseen"] = dict(wrong_not_queried=n_unseen, with_unscoped=n_unscoped, truth_in_result=dict(by_tool),
                         truth_in_summary_or_logs=stronger)
    print(f"미조회 {n_unseen}회 중 지정 없는 호출이 있는 실행 {n_unscoped}회, 그 결과에 정답 이름이 있던 실행: "
          f"{dict(by_tool)}, 호출 그래프 말고도 본 실행 {stronger}회")
    save("unseen", out)


def overviews():
    out = {}
    with ProcessPoolExecutor(5) as pool:
        views = list(pool.map(overview, [(ds, c, t) for (ds, c), t in truths().items()], chunksize=4))
    print("4) 서비스 개요표 (이름순, 전/후 평균). 글자 수와, 단순 변화량으로 세웠을 때 정답 순위")
    for ds in [*DATASETS, "전체"]:
        v = [x for x in views if ds in (x[0][0], "전체")]
        chars, pos = [x[1] for x in v], [x[3] or 999 for x in v]
        out[f"overview|{ds}"] = dict(max_chars=max(chars), median_chars=float(np.median(chars)),
                                     metrics=mean(x[2] for x in v), top1=mean(p == 1 for p in pos),
                                     top3=mean(p <= 3 for p in pos), top5=mean(p <= 5 for p in pos))
        o = out[f"overview|{ds}"]
        print(f"{ds:8} 지표 {o['metrics']:4.0f}개  글자 중앙 {o['median_chars']:6.0f} 최대 {o['max_chars']:6}  "
              f"정답 1등 {o['top1']:.2f} 3등 안 {o['top3']:.2f} 5등 안 {o['top5']:.2f}")
    save("overview", out)


def rule_case(job):
    """조건 × 보는 줄 수마다: A2가 맞나, 순위에 없는 서비스 안에서 A2로 고르면 맞나."""
    ds, case, truth, ranked, cand = job
    order = [s for s in change_order(*before_after(ds, case)[1:]) if s in cand]
    shown = {to_service(r) for r in ranked} & cand
    out = {"A2": order[:1] == [truth]}
    for cond, hidden in (("자연", set()), ("정답+미끼2", {truth} | set(pick_decoys(case, shown, truth, 2)))):
        rows = [r for r in ranked if to_service(r) not in hidden]
        for k in (20, 100):
            missing = cand - {to_service(r) for r in rows[:k]}
            pick = next((s for s in order if s in missing), order[0])
            out[f"{cond} 빠진 곳만 {k}등"] = pick == truth
    return ds, out


def rules():
    truth, out = truths(), {}
    full = rankings([(ds, c, "metrics") for ds, c in truth])
    jobs = [(ds, c, t, [r["name"] for r in full[ds, c, "metrics"]["ranked"]],
             {to_service(s.lower()) for s in task(ds, c)["candidate_services"]}) for (ds, c), t in truth.items()]
    with ProcessPoolExecutor(5) as pool:
        res = list(pool.map(rule_case, jobs, chunksize=4))
    print("6) LLM 없는 규칙의 1등 정답률")
    for ds in [*DATASETS, "전체"]:
        v = [o for d, o in res if ds in (d, "전체")]
        out[f"rules|{ds}"] = {k: mean(o[k] for o in v) for k in v[0]}
        print(f"{ds:8} " + "  ".join(f"{k} {x:.2f}" for k, x in out[f"rules|{ds}"].items()))
    print("7) 개발셋과 (시스템, 서비스, 장애)가 같은 평가 케이스")
    dev_combo, total, twins = defaultdict(set), 0, 0
    for ds in DATASETS:
        for a in dev(ds):
            dev_combo[ds[-2:], a["service"], a["fault"]].add(ds)
    combos = [set(), set()]
    for ds in DATASETS:
        ids = set(Path("splits/eval.txt" if ds == "re2-ob" else f"splits/{ds}/eval.txt").read_text().split())
        for a in jsonl(f"agent_tasks/{ds}.answers.jsonl"):
            if a["case_id"] in ids:
                twin = bool(dev_combo[ds[-2:], a["service"], a["fault"]] - {ds})
                total, twins = total + 1, twins + twin
                combos[twin].add((ds, a["service"], a["fault"]))
    out["twins"] = dict(eval_cases=total, with_twin=twins, combos_without=len(combos[0]), combos_with=len(combos[1]))
    print(out["twins"])
    save("rules", out)


def fast():
    out, truth = {}, truths()
    combo = {(ds, a["case_id"]): f"{ds}/{a['source'].rsplit('/', 1)[0]}" for ds in DATASETS for a in dev(ds)}
    full = rankings([(ds, c, "metrics") for ds, c in truth])

    print("1) 찍기 기준선: 메트릭 순위 100등까지 펼쳤을 때 빠진 서비스 중 하나를 고르는 전략의 기대 정답률")
    print(f"{'':8} {'n':>4} {'후보':>5} " + " ".join(f"미끼{k}개" for k in DECOYS))
    guess = defaultdict(list)
    for (ds, case), t in truth.items():
        cand = {to_service(s.lower()) for s in task(ds, case)["candidate_services"]}
        shown = {to_service(r["name"]) for r in full[ds, case, "metrics"]["ranked"]} & cand
        row = []
        for k in DECOYS:
            missing = cand - (shown - {t} - set(pick_decoys(case, shown, t, k)))
            row.append(1 / len(missing))
        guess[ds].append((len(cand), row))
    for ds in [*DATASETS, "전체"]:
        g = [x for d in DATASETS if ds in (d, "전체") for x in guess[d]]
        vals = [mean(r[i] for _, r in g) for i in range(len(DECOYS))]
        out[f"guess|{ds}"] = dict(n=len(g), candidates=mean(c for c, _ in g), by_decoys=vals)
        print(f"{ds:8} {len(g):4} {mean(c for c, _ in g):5.0f} " + " ".join(f"{v:5.2f}" for v in vals))

    runs = load_all()
    print("\n2) 근거 있는 정답 (맞힘 + 정답 서비스 조회)")
    for ds in [*DATASETS, "전체"]:
        line = []
        for cond in ("자연", "숨김"):
            v = [x for (d, c, _), rs in runs.items() if c == cond and ds in (d, "전체") for x in rs.values()]
            ok, grounded = mean(x["ok"] for x in v), mean(x["ok"] and x["inspected"] for x in v)
            out[f"grounded|{ds}|{cond}"] = dict(ac1=ok, grounded=grounded)
            line.append(f"{cond} {ok:.2f} / {grounded:.2f}")
        print(f"{ds:8} " + "   ".join(line))

    print("\n5) 통계")
    keys = sorted(truth)
    maj = {c: [sum(runs[ds, c, r][case]["ok"] for r in (1, 2, 3)) >= 2 for ds, case in keys] for c in ("자연", "숨김")}
    cl = [combo[k] for k in keys]
    deff_hide = cluster_stats(maj["숨김"], cl)
    deff_nat = cluster_stats(maj["자연"], cl)
    deff_diff = cluster_stats([int(a) - int(b) for a, b in zip(maj["숨김"], maj["자연"])], cl)
    ev = {}
    for ds in DATASETS:
        ids = set(Path("splits/eval.txt" if ds == "re2-ob" else f"splits/{ds}/eval.txt").read_text().split())
        ev[ds] = [a["source"].rsplit("/", 1)[0] for a in jsonl(f"agent_tasks/{ds}.answers.jsonl") if a["case_id"] in ids]
    n_eval, k_eval = sum(map(len, ev.values())), sum(len(set(v)) for v in ev.values())
    # 자연 조건에서 회차 사이의 차이 = 장치가 아무 효과도 없을 때 생기는 불일치
    noise = [int(runs[ds, "자연", 1][case]["ok"]) - int(runs[ds, "자연", 2][case]["ok"]) for ds, case in keys]
    half = lambda var, n, d: 1.96 * (var * d / n) ** 0.5
    s = dict(dev_combos=len(set(cl)), eval_cases=n_eval, eval_combos=k_eval, deff_hide=deff_hide, deff_natural=deff_nat,
             deff_diff=deff_diff, noise_discordance=mean(abs(x) for x in noise))
    s["ci_half_natural_noeffect"] = half(np.var(noise), n_eval, max(1, cluster_stats(noise, cl)))
    d = max(deff_hide, deff_diff, 1)
    for gain in (0.10, 0.15, 0.20, 0.30):
        lost = 0.05  # 장치가 새로 틀리게 만드는 비율을 5%로 가정
        var = (gain + 2 * lost) - gain ** 2
        s[f"ci_half_gain_{gain:.2f}"] = half(var, n_eval, d)
        se = (var * d / n_eval) ** 0.5
        s[f"power_gain_{gain:.2f}"] = float(np.mean(np.random.default_rng(0).normal(gain, se, 20000) > 1.96 * se))
        s[f"dev_ci_half_gain_{gain:.2f}"] = half(var, len(keys), d)
    out["stats"] = {k: float(v) for k, v in s.items()}
    for k, v in s.items():
        print(f"  {k:28} {v:.3f}")
    save("fast", out)


if __name__ == "__main__":
    assert cluster_stats([1, 1, 0, 0], "aabb") == 2 and mcnemar(0, 0) == 1  # 조합 안이 똑같으면 설계 효과 = 조합 크기
    assert set(pick_decoys("x", {"a", "b", "c", "frontend"}, "a", 5)) == {"b", "c"}
    {"fast": fast, "unseen": unseen, "overview": overviews, "rules": rules}[sys.argv[1]]()
