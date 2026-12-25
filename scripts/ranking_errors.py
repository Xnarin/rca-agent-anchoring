"""순위표(BARO)가 자연 상태에서 어떻게 틀리나. 개발셋 258케이스, API 호출 없음.

    python scripts/ranking_errors.py

1. 정답 서비스가 메트릭 순위 몇 등에 있나 (20등 = Agent 도구의 기본 길이)
2. 1등 지표의 장애 전 IQR이 0인가. 0이면 RobustScaler가 1로 나눠서 표준화가 안 된 원래 값이 점수가 된다.
   그런 지표를 건너뛰면 1등 정확도는 얼마가 되나 (top1_skip_zero)
3. 정답이 순위 아래쪽에 있을 때 Haiku(낮음, 자연 조건 3회)의 AC@1도 낮아지나
"""
import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from aggregate import jsonl  # noqa: E402
from conditions import run_dir  # noqa: E402
from RCAEval.agent.toolkit import CaseToolkit  # noqa: E402
from RCAEval.benchmark.scoring import to_service  # noqa: E402


def first_scaled(job):
    """1등의 IQR이 0인가, IQR이 0인 지표를 건너뛰면 몇 번째 줄이 1등인가."""
    ds, case, names = job
    kit = CaseToolkit(f"agent_tasks/{ds}/cases/{case}")
    data = kit.standard_metrics()
    before = data[data["time"] < kit.inject_time]
    for i, name in enumerate(names):
        q1, q3 = np.nanpercentile(before[name].to_numpy(float), [25, 75])
        if q3 > q1:
            return i
    return None


def main():
    truth = {a["case_id"]: a["service"] for f in Path("agent_tasks").glob("*.dev.answers.jsonl") for a in jsonl(f)}
    ranks = {tuple(r["key"][:2]): r["result"]["ranked"] for r in jsonl(Path("runs/_rankings.jsonl")) if r["key"][2] == "metrics"}
    assert {c for _, c in ranks} == set(truth), "runs/_rankings.jsonl이 개발셋 전체가 아니다 (conditions.py를 먼저 실행)"
    keys = sorted(ranks)
    with ProcessPoolExecutor(5) as pool:
        first = dict(zip(keys, pool.map(first_scaled, [(*k, [r["name"] for r in ranks[k]]) for k in keys], chunksize=6)))
    hits = defaultdict(list)
    for ds in {k[0] for k in keys}:
        for rep in (1, 2, 3):
            for e in jsonl(run_dir(ds, "자연", rep) / "eval_cases.jsonl"):
                hits[e["case_id"]].append(e["service_rank"] == 1)
    by_pos = defaultdict(list)
    rows, names = defaultdict(Counter), defaultdict(Counter)
    for k in keys:
        services = [to_service(r["name"]) for r in ranks[k]]
        t = truth[k[1]]
        pos = services.index(t) + 1 if t in services else 999
        band = "1등" if pos == 1 else "2~3등" if pos <= 3 else "4~10등" if pos <= 10 else "11등 이하"
        by_pos[band].append(sum(hits[k[1]]) / len(hits[k[1]]))
        for ds in (k[0], "합계"):
            c = rows[ds]
            c["n"] += 1
            for n in (1, 3, 5, 20):
                c[f"top{n}"] += pos <= n
            c["zero"] += int(first[k] != 0)
            c["top1_skip_zero"] += first[k] is not None and services[first[k]] == t
            c["zero_wrong"] += int(first[k] != 0 and pos > 1)
            c["other_wrong"] += int(first[k] == 0 and pos > 1)
        names[k[0]][ranks[k][0]["name"], bool(first[k] != 0)] += 1
    for ds, c in rows.items():
        print(ds, dict(c), names[ds].most_common(3) if ds in names else "")
    pos_table = {b: {"n": len(v), "haiku_ac1": round(sum(v) / len(v), 3)} for b, v in by_pos.items()}
    print(pos_table)
    Path("runs/ranking_errors.json").write_text(json.dumps({"datasets": rows, "by_position": pos_table}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
