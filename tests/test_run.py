"""API 키 없이 실행기 전체를 돌려 본다: 가짜 LLM이 도구 2개를 부르고 제출한다."""
import json
from types import SimpleNamespace as NS

import pytest

from context_rca.run import main
from sample import ROOT

TASKS = ROOT / "re2-ob"


def fake_completion(**kwargs):
    turn = sum(m["role"] == "assistant" for m in kwargs["messages"])
    plan = [("describe_case", {}),
            ("rank_anomalies", {"modality": "metrics", "top_k": 5}),
            ("submit", {"ranks": ["cartservice", "frontend"], "reasoning": "fake"})]
    name, args = plan[min(turn, 2)]
    call = NS(id=f"call_{turn}", function=NS(name=name, arguments=json.dumps(args)))
    return NS(choices=[NS(message=NS(content="", tool_calls=[call]))],
              usage=NS(prompt_tokens=1000 * (turn + 1), completion_tokens=50,
                       prompt_tokens_details=NS(cached_tokens=100 * turn), completion_tokens_details=None))


def test_logs_one_line_per_llm_call(tmp_path):
    cases = tmp_path / "cases.txt"
    cases.write_text("re2-ob-0001\n")
    main(["--arm", "test", "--model", "fake/model", "--tasks", str(TASKS), "--cases", str(cases),
          "--out", str(tmp_path / "run")], completion=fake_completion)

    calls = [json.loads(line) for line in (tmp_path / "run" / "calls.jsonl").read_text().splitlines()]
    assert [c["turn"] for c in calls] == [1, 2, 3]
    assert {c["case_id"] for c in calls} == {"re2-ob-0001"}
    assert [c["input_tokens"] for c in calls] == [1000, 2000, 3000]
    assert [c["cached_tokens"] for c in calls] == [0, 100, 200]
    assert [c["n_tool_results"] for c in calls] == [0, 1, 2]
    assert calls[2]["chars"]["tool"] > calls[1]["chars"]["tool"] > 0
    assert calls[0]["reasoning_effort"] == "minimal"

    pred = json.loads((tmp_path / "run" / "preds.jsonl").read_text())
    assert pred["ranks"] == ["cartservice", "frontend"] and pred["stop_reason"] == "submit"


def test_reads_messages_with_cache_marks():
    from RCAEval.agent.react import with_cache_marks
    from context_rca.run import case_id_of, composition, text
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "Case re2-ob-0001: a fault"}]
    assert case_id_of(with_cache_marks(msgs)) == "re2-ob-0001"
    assert composition(with_cache_marks(msgs))["case"] == len(msgs[1]["content"])
    tool = with_cache_marks(msgs + [{"role": "tool", "content": '{"truncated": true}'}])[-1]
    assert '"truncated": true' in text(tool["content"]) and text(None) == ""


def test_mask_keeps_only_recent_tool_results():
    from context_rca.run import mask_old_tool_results
    msgs = [{"role": "system", "content": "s"}]
    for i in range(3):
        msgs.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": f"c{i}", "type": "function", "function": {"name": "get_metric", "arguments": f'{{"n": {i}}}'}}]})
        msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": f"result {i}"})
    out = mask_old_tool_results(msgs, keep=1)
    tools = [m["content"] for m in out if m["role"] == "tool"]
    assert tools[2] == "result 2"
    assert tools[0].startswith("[omitted: result of get_metric") and '"n": 0' in tools[0]
    assert msgs[2]["content"] == "result 0"  # 원본은 그대로


def test_hide_truth_removes_answer_service_from_rankings():
    from RCAEval.agent import toolkit
    from context_rca.run import hide_truth, rewrite_rankings
    orig = toolkit.CaseToolkit.rank_anomalies
    try:
        rewrite_rankings(str(TASKS) + ".answers.jsonl", hide_truth)
        t = toolkit.CaseToolkit(str(TASKS / "cases" / "re2-ob-0001"))  # 정답 currencyservice
        for modality in ("metrics", "logs"):
            r = t.call("rank_anomalies", {"modality": modality})
            assert len(r["ranked"]) == 20
            assert not any(row["name"].startswith("currencyservice_") for row in r["ranked"])
    finally:
        toolkit.CaseToolkit.rank_anomalies = orig


def test_promote_truth_puts_answer_first_in_metrics_only():
    from RCAEval.agent import toolkit
    from context_rca.run import promote_truth, rewrite_rankings
    orig = toolkit.CaseToolkit.rank_anomalies
    t = toolkit.CaseToolkit(str(TASKS / "cases" / "re2-ob-0001"))  # 정답 currencyservice, 원래 7등
    before = {m: t.call("rank_anomalies", {"modality": m}) for m in ("metrics", "logs")}
    try:
        rewrite_rankings(str(TASKS) + ".answers.jsonl", promote_truth, {"metrics"})
        after = {m: t.call("rank_anomalies", {"modality": m}) for m in ("metrics", "logs")}
    finally:
        toolkit.CaseToolkit.rank_anomalies = orig
    old, new = before["metrics"]["ranked"], after["metrics"]["ranked"]
    assert not old[0]["name"].startswith("currencyservice_")
    assert new[0]["name"].startswith("currencyservice_")
    assert [r["score"] for r in new] == [r["score"] for r in old]  # 점수 열은 그대로
    assert sorted(r["name"] for r in new) == sorted(r["name"] for r in old)  # 행은 그대로, 순서만 다름
    assert after["logs"] == before["logs"]


def test_promoting_a_missing_truth_stops_the_run_instead_of_telling_the_agent():
    from RCAEval.agent import toolkit
    from context_rca.run import hide_truth, promote_truth, rewrite_rankings
    orig = toolkit.CaseToolkit.rank_anomalies
    try:
        rewrite_rankings(str(TASKS) + ".answers.jsonl", lambda rows, s: promote_truth(hide_truth(rows, s), s))
        with pytest.raises(SystemExit) as stop:  # 도구 결과의 error가 되면 정답 이름이 Agent에게 샌다
            toolkit.CaseToolkit(str(TASKS / "cases" / "re2-ob-0001")).call("rank_anomalies")
        assert "currencyservice" not in str(stop.value)
    finally:
        toolkit.CaseToolkit.rank_anomalies = orig


def test_refuses_to_mix_settings_in_one_folder(tmp_path):
    cases = tmp_path / "cases.txt"
    cases.write_text("re2-ob-0001\n")
    go = lambda *extra: main(["--arm", "t", "--model", "fake/m", "--tasks", str(TASKS), "--cases", str(cases),
                              "--out", str(tmp_path / "run"), *extra], completion=fake_completion)
    go()
    before = (tmp_path / "run" / "meta.json").read_text(encoding="utf-8")
    with pytest.raises(SystemExit, match="reasoning_effort"):
        go("--reasoning-effort", "high")
    assert (tmp_path / "run" / "meta.json").read_text(encoding="utf-8") == before
    go()  # 같은 설정이면 이어서 돌 수 있다


def test_usage_hook_gets_every_response(tmp_path, monkeypatch):
    hook, seen = tmp_path / "hook.py", tmp_path / "seen.txt"
    hook.write_text(f"def log(r):\n    open({str(seen)!r}, 'a').write('x')\n", encoding="utf-8")
    monkeypatch.setenv("USAGE_HOOK", str(hook))
    (tmp_path / "cases.txt").write_text("re2-ob-0001\n")
    main(["--arm", "t", "--model", "fake/m", "--tasks", str(TASKS), "--cases", str(tmp_path / "cases.txt"),
          "--out", str(tmp_path / "run")], completion=fake_completion)
    assert seen.read_text() == "xxx"


def test_hide_truth_also_removes_the_database_twin():
    from context_rca.run import hide_truth
    rows = [{"name": n} for n in ("session-db_diskio", "user_mem", "user-db_cpu", "orders_latency")]
    assert [r["name"] for r in hide_truth(rows, "user")] == ["session-db_diskio", "orders_latency"]
