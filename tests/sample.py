"""테스트가 쓸 데이터 폴더. RCAEval 데이터를 받아 두었으면 그것을, 없으면(GitHub 자동 테스트) 작은 가짜 데이터를 만들어 쓴다.

가짜 데이터는 모양만 re2-ob과 같고 값은 모두 난수다. 정답 서비스는 테스트가 기대하는 두 곳으로 맞췄다.
"""
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

SERVICES = ["adservice", "cartservice", "checkoutservice", "currencyservice", "emailservice", "frontend",
            "paymentservice", "productcatalogservice", "recommendationservice", "shippingservice"]
START, HALF = 1_700_000_000, 120
INJECT, END = START + HALF, START + 2 * HALF


def write_case(folder, case, truth, rng):
    folder.mkdir(parents=True)
    t = np.arange(START, END)

    def table(name, columns, times, jumps):
        """장애 뒤에 jumps배만큼 뛰는 시계열. 나머지는 잡음만 있다."""
        noise = rng.normal(10, 1, (len(times), len(columns)))
        noise[times >= INJECT] += [jumps.get(c, 0) for c in columns]
        pd.DataFrame(noise, columns=columns).assign(time=times)[["time", *columns]].to_csv(folder / name, index=False)

    metrics = [f"{s}_{m}" for m in ("cpu", "mem", "latency", "workload") for s in SERVICES]
    # 정답보다 크게 뛰는 무고한 서비스를 하나 둬서 정답이 1등이 아니게 한다
    table("metrics.csv", metrics, t, {f"{truth}_cpu": 30, "frontend_latency": 60})
    buckets = np.arange(START, END, 15)
    logs = [f"{SERVICES[i % 10]}_{i + 1}" for i in range(40)]
    spans = [f"{s}_{op}" for op in ("Get", "List", "Put") for s in SERVICES]
    table("logts.csv", logs, buckets, {})
    table("tracets_lat.csv", spans, buckets, {f"{truth}_Get": 40})
    table("tracets_err.csv", spans, buckets, {})
    (folder / "log_templates.json").write_text(json.dumps({str(i + 1): {"template": f"message {i + 1}"} for i in range(40)}))
    pd.DataFrame({"time": "00:00", "timestamp": t * 10**9, "container_name": rng.choice(SERVICES, len(t)),
                  "message": "error: connection refused"}).to_csv(folder / "logs.csv", index=False)
    calls = [("frontend", ""), ("checkoutservice", "a"), ("cartservice", "b"), ("emailservice", "b")]
    pd.DataFrame([dict(traceID=f"t{i}", spanID=f"{'abcd'[j]}{i}", serviceName=s, operationName="Get", startTime=int(sec) * 10**6,
                       duration=1000 + i, statusCode="", parentSpanID=parent and f"{parent}{i}")
                  for i, sec in enumerate(t) for j, (s, parent) in enumerate(calls)]).to_csv(folder / "traces.csv", index=False)
    files = {"metrics": "metrics.csv", "logs": "logs.csv", "logts": "logts.csv", "traces": "traces.csv",
             "tracets_err": "tracets_err.csv", "tracets_lat": "tracets_lat.csv", "log_templates": "log_templates.json"}
    (folder / "task.json").write_text(json.dumps(dict(
        schema_version=1, case_id=case, dataset="re2-ob", system="Online Boutique", inject_time=INJECT,
        standard_window={"start": START, "end": END}, files=files, candidate_services=SERVICES, candidate_indicators=metrics)))


def tasks_root():
    real = Path(__file__).resolve().parents[1] / "agent_tasks"
    if (real / "re2-ob").exists():
        return real
    root, rng = Path(tempfile.mkdtemp(prefix="context-rca-")), np.random.default_rng(0)
    cases = {"re2-ob-0001": "currencyservice", "re2-ob-0033": "checkoutservice"}
    for case, truth in cases.items():
        write_case(root / "re2-ob" / "cases" / case, case, truth, rng)
    (root / "re2-ob" / "manifest.json").write_text(json.dumps({"case_ids": list(cases)}))
    (root / "re2-ob.answers.jsonl").write_text("".join(
        json.dumps(dict(case_id=c, source=f"{s}_cpu/1", service=s, fault="cpu")) + "\n" for c, s in cases.items()))
    return root


ROOT = tasks_root()
