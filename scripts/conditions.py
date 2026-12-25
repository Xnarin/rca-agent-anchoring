"""Haiku(낮음)의 자연 / 정답 숨김 / 정답 승격을 3회 다수결로 비교하고, 순위 밖 서비스를 조사했는지 센다.

    python scripts/conditions.py [데이터셋 ...]     # 표 + runs/conditions_haiku_low.json

순위에 무엇이 보였는지는 실행 기록에 없다(글자 수만 있음). 그래서 같은 조작을 다시 적용해 재현한다.
조작 전 순위는 runs/_rankings.jsonl에 저장해 두 번째 실행부터는 다시 계산하지 않는다.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from aggregate import DATASETS, cases_of, jsonl, mcnemar  # noqa: E402
from RCAEval.agent import toolkit  # noqa: E402
from RCAEval.benchmark.scoring import to_service  # noqa: E402

from context_rca.run import hide_truth, promote_truth  # noqa: E402

CONDS = {"자연": None, "숨김": hide_truth, "승격": promote_truth}
CACHE = Path("runs/_rankings.jsonl")


def run_dir(ds, cond, rep):
    prefix = {"자연": "d0", "승격": "promote", "숨김": "hide2" if ds.endswith("-ss") else "anchor"}[cond]
    if ds == "re2-ob":
        return Path(f"runs/{'d0_haiku' if cond == '자연' else prefix + '_haiku_low'}_dev_r{rep}")
    return Path(f"runs/{ds}/{prefix}_haiku_low_dev_r{rep}")


def full_ranking(key):
    ds, case, modality = key
    result = toolkit.CaseToolkit(f"agent_tasks/{ds}/cases/{case}").rank_anomalies(modality, 100)
    return key, result


def rankings(keys):
    have = {tuple(r["key"]): r["result"] for r in jsonl(CACHE)} if CACHE.exists() else {}
    todo = sorted(set(keys) - set(have))
    if todo:
        with ProcessPoolExecutor(5) as pool, open(CACHE, "a", encoding="utf-8") as f:
            for key, result in pool.map(full_ranking, todo, chunksize=4):
                have[key] = result
                f.write(json.dumps({"key": key, "result": result}, ensure_ascii=False) + "\n")
    return have


def modality_of(call):
    return (call["args"] or {}).get("modality") or "metrics"


def rank_calls(calls):
    return [c for c in calls if c["tool"] == "rank_anomalies" and c["ok"]]


def shown_rows(call, full, cond, truth):
    """이 rank_anomalies 호출에서 Agent가 실제로 본 행 이름들 (조작, top_k, 8,000자 제한까지 재현)."""
    args = call["args"] or {}
    rows = full["ranked"]
    if cond == "숨김" or (cond == "승격" and modality_of(call) == "metrics"):
        rows = CONDS[cond](rows, truth)
    result = {**full, "ranked": rows[: toolkit.clamp(args.get("top_k"), 20, 1, 100)]}
    return [r["name"] for r in toolkit.cap(result)["ranked"]]


def queried(calls):
    """순위 도구 말고 서비스를 지정해 조회한 서비스들 (공식 inspected_root와 같은 기준)."""
    return {to_service(v.strip().lower()) for c in calls if c["tool"] not in ("rank_anomalies", "submit")
            for k in ("service", "name") if isinstance(v := (c["args"] or {}).get(k), str)}


def load(ds, cond, rep):
    d = run_dir(ds, cond, rep)
    if not (d / "preds.jsonl").exists() or \
            len(jsonl(d / "preds.jsonl")) < json.loads((d / "meta.json").read_text(encoding="utf-8"))["n_cases"]:
        return None  # 아직 도는 중인 실행은 뺀다
    runs = {}
    # calls.jsonl로 세면 안 된다: 2026-12-23 전 기록은 첫 호출의 case_id가 비어 있다
    usage = {p["case_id"]: p["usage"] for p in jsonl(d / "preds.jsonl")}
    for case, e in cases_of(d, ds).items():
        calls = [r for r in jsonl(d / "preds.jsonl.trajectories" / f"{case}.jsonl") if r["type"] == "tool_call"]
        runs[case] = {"ok": e["service_rank"] == 1, "truth": e["service"], "inspected": e["inspected_root"],
                      "top1": to_service(e["top5"][0]) if e["top5"] else None,
                      "calls": calls, "cost": usage[case]["cost_usd"], "turns": usage[case]["steps"]}
    return runs


def main(datasets):
    keys = [(ds, c, r) for ds in datasets for c in CONDS for r in (1, 2, 3)]
    with ThreadPoolExecutor(6) as pool:  # 공식 채점은 별도 프로세스라 동시에 돌려도 된다
        data = {k: x for k, x in zip(keys, pool.map(lambda k: load(*k), keys)) if x}
    full = rankings([(ds, case, modality_of(c))
                     for (ds, _, _), runs in data.items() for case, run in runs.items()
                     for c in rank_calls(run["calls"])])
    for (ds, cond, _), runs in data.items():
        for case, run in runs.items():
            lists = [shown_rows(c, full[ds, case, modality_of(c)], cond, run["truth"]) for c in rank_calls(run["calls"])]
            shown = {to_service(n) for names in lists for n in names}
            asked = queried(run["calls"])
            run["truth_shown"] = run["truth"] in shown
            run["asked_outside"] = bool(asked - shown) if lists else None
            run["n_asked"] = len(asked)
            run["follows_top"] = bool(lists and lists[0]) and run["top1"] == to_service(lists[0][0])

    out = {}
    print(f"{'데이터셋':8} {'조건':4} {'회':>2} {'n':>4} {'AC@1':>6} {'다수결':>6} {'1등따름':>7} {'순위밖조사':>8} "
          f"{'조회수':>5} {'턴':>5} {'$/케이스':>8} | 틀린 실행 중 정답 미조회")
    for ds in [*datasets, "전체"]:
        major = {}
        for cond in CONDS:
            reps = [{(d, k): v for (d, c, rr), x in data.items() if c == cond and rr == r and ds in (d, "전체")
                     for k, v in x.items()} for r in (1, 2, 3)]
            reps = [r for r in reps if r]
            if not reps:
                continue
            runs = [v for r in reps for v in r.values()]
            mean = lambda key: sum(v[key] or 0 for v in runs) / len(runs)
            # 3회가 모두 끝난 케이스만 다수결
            maj = {k: sum(r[k]["ok"] for r in reps) >= 2 for k in reps[0] if len(reps) == 3 and all(k in r for r in reps)}
            major[cond] = maj
            wrong = [v for v in runs if not v["ok"]]
            unseen = sum(not v["inspected"] for v in wrong)
            row = dict(reps=len(reps), n_runs=len(runs), n_cases=len(reps[0]), ac1=mean("ok"),
                       majority=sum(maj.values()) / len(maj) if maj else None, follows_top=mean("follows_top"),
                       asked_outside=mean("asked_outside"), n_asked=mean("n_asked"), turns=mean("turns"),
                       cost=mean("cost"), wrong=len(wrong), wrong_not_inspected=unseen,
                       wrong_truth_not_shown=sum(not v["truth_shown"] for v in wrong),
                       unstable=sum(len({r[k]["ok"] for r in reps}) > 1 for k in maj))
            out[f"{ds}|{cond}"] = row
            print(f"{ds:8} {cond:4} {len(reps):2} {row['n_cases']:4} {row['ac1']:6.2f} "
                  f"{row['majority'] if row['majority'] is not None else float('nan'):6.2f} {row['follows_top']:7.2f} "
                  f"{row['asked_outside']:8.2f} {row['n_asked']:7.1f} {row['turns']:5.1f} {row['cost']:8.4f} | "
                  f"{unseen}/{len(wrong)}")
        for cond in ("숨김", "승격"):
            both = set(major.get("자연", {})) & set(major.get(cond, {}))
            if both:
                b = sum(major["자연"][k] and not major[cond][k] for k in both)
                c = sum(major[cond][k] and not major["자연"][k] for k in both)
                out[f"{ds}|자연 vs {cond}"] = dict(n=len(both), lost=b, gained=c, p=mcnemar(b, c))
                print(f"{ds:8} 자연→{cond}: 맞다가 틀림 {b}, 틀리다가 맞음 {c}, p={mcnemar(b, c):.1e} (n={len(both)}, 다수결)")
    if set(datasets) == set(DATASETS):
        Path("runs/conditions_haiku_low.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:] or DATASETS)
