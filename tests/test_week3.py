"""3주차 조건과 장치 (API 없음): 미끼 숨김, 순위 없음(C1), 개요 도구(M0), 누락 안내(M1)."""
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from RCAEval.agent import prompt, react, toolkit
from RCAEval.benchmark.scoring import to_service
from context_rca.run import OMISSION_TEXT, OVERVIEW_TEXT, REVIEW_TEXT, arm_prompt, main, pick_decoys, rewrite_rankings, hide_truth

ROOT = Path(__file__).resolve().parents[1] / "agent_tasks"
TASKS = ROOT / "re2-ob"
CASE = "re2-ob-0033"  # 정답 checkoutservice


@pytest.fixture(autouse=True)
def restore(monkeypatch):
    """main()은 프로세스 전체의 도구를 바꾸므로 테스트마다 되돌린다."""
    for name in ("TOOLS", "TOOL_NAMES", "cap"):
        monkeypatch.setattr(toolkit, name, getattr(toolkit, name))
    for name in ("rank_anomalies", "describe_case", "trace_summary", "call", "submit"):
        monkeypatch.setattr(toolkit.CaseToolkit, name, getattr(toolkit.CaseToolkit, name))
    monkeypatch.setattr(toolkit.CaseToolkit, "service_overview", None, raising=False)
    monkeypatch.setattr(prompt, "SYSTEM_PROMPTS", dict(prompt.SYSTEM_PROMPTS))


def scripted(plan, seen):
    """정해진 도구를 차례로 부르고, 받은 요청(메시지·도구 목록)을 seen에 남기는 가짜 LLM."""
    def completion(**kw):
        seen.append(json.loads(json.dumps({"messages": kw["messages"], "tools": kw["tools"]})))
        turn = sum(m["role"] == "assistant" for m in kw["messages"])
        name, args = plan[turn]
        call = NS(id=f"call_{turn}", function=NS(name=name, arguments=json.dumps(args)))
        return NS(choices=[NS(message=NS(content="", tool_calls=[call]))],
                  usage=NS(prompt_tokens=10, completion_tokens=5, prompt_tokens_details=None,
                           completion_tokens_details=None))
    return completion


SUBMIT = ("submit", {"ranks": ["cartservice"], "reasoning": "fake"})


def run(tmp_path, plan, *flags, case=CASE):
    seen = []
    (tmp_path / "cases.txt").write_text(case + "\n")
    main(["--arm", "t", "--model", "fake/m", "--tasks", str(TASKS), "--cases", str(tmp_path / "cases.txt"),
          "--out", str(tmp_path / "out"), *flags], completion=scripted(plan + [SUBMIT], seen))
    results = [json.loads(m["content"]) for m in seen[-1]["messages"] if m["role"] == "tool"]
    return seen, results


def test_all_devices_off_sends_exactly_the_reference_request(tmp_path):
    plan = [("describe_case", {}), ("rank_anomalies", {"modality": "metrics"}), ("trace_summary", {})]
    seen, reference = run(tmp_path, plan)[0], []
    react.run_case(str(TASKS / "cases" / CASE), "fake/m", completion=scripted(plan + [SUBMIT], reference))
    assert seen == reference


def test_primary_condition_hides_truth_and_two_fixed_decoys_everywhere(tmp_path):
    answer = next(a for a in map(json.loads, open(str(TASKS) + ".answers.jsonl")) if a["case_id"] == CASE)
    plan = [("rank_anomalies", {"modality": m, "top_k": 100}) for m in ("metrics", "logs", "trace_latency", "trace_errors")]
    kit = toolkit.CaseToolkit(str(TASKS / "cases" / CASE))
    full = {a["modality"]: kit.rank_anomalies(**a) for _, a in plan}
    services = lambda r: {to_service(x["name"]) for x in r["ranked"]}
    candidates = {to_service(s) for s in kit.task["candidate_services"]}
    decoys = set(pick_decoys(CASE, services(full["metrics"]) & candidates, answer["service"], 2))
    assert len(decoys) == 2 and not decoys & {answer["service"], "frontend"}

    seen, results = run(tmp_path, plan, "--hide-truth", "--decoys", "2")
    gone = decoys | {answer["service"]}
    for r in results:
        before = full[r["modality"]]
        assert not services(r) & gone
        if not r.get("truncated"):  # 나머지 행은 순서까지 그대로
            assert r["ranked"] == [x for x in before["ranked"] if to_service(x["name"]) not in gone]
        assert before["n_series"] - r["n_series"] == sum(to_service(x["name"]) in gone for x in before["ranked"])
    sent = json.dumps(seen)
    assert answer["source"] not in sent and "decoy" not in sent and "hide" not in sent


def test_decoy_only_removes_one_innocent_service_and_keeps_truth():
    shown = {"a", "b", "c", "d", "frontend"}
    assert pick_decoys("x", shown, "a", 1) == pick_decoys("x", shown, "a", 2)[:1]
    rewrite_rankings(str(TASKS) + ".answers.jsonl", lambda rows, _: rows, n_decoys=1)
    kit = toolkit.CaseToolkit(str(TASKS / "cases" / CASE))
    names = {to_service(r["name"]) for r in kit.rank_anomalies("metrics", 100)["ranked"]}
    assert "checkoutservice" in names and not names & kit._cache["decoys"] and len(kit._cache["decoys"]) == 1


def test_no_ranking_leaves_no_trace_of_the_tool(tmp_path, monkeypatch):
    monkeypatch.setattr("context_rca.run.rewrite_rankings", None)  # 정답을 읽는 함수. 부르면 실패한다
    seen, results = run(tmp_path, [("describe_case", {}), ("trace_summary", {}), ("get_metric", {"name": "x"}),
                                   ("search_logs", {"pattern": "error"})], "--no-ranking")
    assert "rank_anomalies" not in json.dumps(seen)
    assert len(seen[0]["tools"]) == len(react.TOOL_SPECS) - 1
    assert results[0]["telemetry"]["metrics"] == "1 s samples; use list_metrics, get_metric"
    refused = toolkit.CaseToolkit(str(TASKS / "cases" / CASE)).call("rank_anomalies", {})
    assert "unknown tool" in refused["error"]
    assert any(t["function"]["name"] == "rank_anomalies" for t in react.TOOL_SPECS)  # 공용 목록은 그대로


def test_no_ranking_scrubs_the_trace_note():
    from context_rca.run import remove_ranking_tool
    toolkit.CaseToolkit.trace_summary = lambda self: {
        "rows": [], "note": "these traces carry no status codes; see rank_anomalies(trace_errors)"}
    remove_ranking_tool()
    kit = toolkit.CaseToolkit(str(TASKS / "cases" / CASE))
    assert kit.trace_summary()["note"] == "these traces carry no status codes"


@pytest.mark.parametrize("ds", ["re2-ob", "re2-tt", "re1-ss"])
def test_overview_covers_every_service_without_scores(ds):
    if not (ROOT / ds).exists():
        pytest.skip(f"{ds} 데이터가 없다 (rcaeval-agent export --dataset {ds} --out agent_tasks)")
    from context_rca.run import add_overview_tool
    add_overview_tool()
    assert toolkit.TOOL_NAMES[-1] == "submit"
    kit = toolkit.CaseToolkit(str(next((ROOT / ds / "cases").iterdir())))
    first = kit.call("service_overview")
    pages = [first] + [kit.call("service_overview", {"page": p}) for p in range(2, first["n_pages"] + 1)]
    assert not any(p.get("truncated") or p.get("error") for p in pages)
    names = [r["service"] for p in pages for r in p["services"]]
    assert names == sorted(names) and len(names) == len(set(names)) == first["n_services"]
    assert set(names) == set(kit.list_metrics()["metrics_by_service"])
    assert not {"score", "rank", "change"} & {k for p in pages for r in p["services"] for k in r}
    row = first["services"][0]
    indicator = next(k for k in row if k != "service")
    shown = kit.get_metric(f"{row['service']}_{indicator}", start=kit.window["start"], end=kit.window["end"])
    assert row[indicator][0] == pytest.approx(shown["before_inject"]["mean"], rel=0.02, abs=1e-3)


def test_overview_and_warning_only_add_their_own_sentence(tmp_path):
    base = prompt.system_prompt()
    added = lambda **k: prompt.system_prompt(arm_prompt(**k))
    m0, m1 = added(overview=1), added(warn_omission=1)
    tool = " service_overview shows every service's metrics before and after the inject time."
    warn = (" The ranking may omit the true root cause entirely. Compare it with candidate_services, "
            "and check services that the ranking does not show.")
    assert m0.replace(tool, "") == base and m1.replace(warn, "") == base and m0 != base != m1
    assert arm_prompt() == prompt.PROMPT_VERSION
    for v, text in OVERVIEW_TEXT.items():
        assert added(overview=v).replace(f" {text}", "") == base
    for v, text in OMISSION_TEXT.items():
        assert added(warn_omission=v).replace(f" {text}", "") == base
    names = [arm_prompt(overview=v) for v in OVERVIEW_TEXT] + [arm_prompt(warn_omission=v) for v in OMISSION_TEXT]
    assert names[0] == "2+overview" and len(set(names)) == len(names)  # 판마다 기록에 남는 이름이 다르다
    seen, results = run(tmp_path, [("service_overview", {})], "--overview", "2", "--hide-truth", "--decoys", "2")
    assert OVERVIEW_TEXT[2] in json.dumps(seen[0]["messages"]).replace("\\u2019", "'")
    assert "checkoutservice" in {r["service"] for r in results[0]["services"]}  # 원자료라 정답도 보인다
    assert len(seen[0]["tools"]) == len(react.TOOL_SPECS) + 1


ANSWER = ("submit", {"ranks": ["emailservice_cpu", "emailservice_mem", "cartservice", "adservice", "frontend"], "reasoning": "x"})


def test_review_returns_the_first_answer_once_and_shows_only_its_candidates(tmp_path):
    flags = ["--overview", "2", "--hide-truth", "--decoys", "2"]
    seen, results = run(tmp_path, [ANSWER], *flags, "--review")
    back = results[0]
    assert back["accepted"] is False and back["message"] == REVIEW_TEXT[1]
    assert [r["service"] for r in back["candidates"]] == ["adservice", "cartservice", "emailservice"]  # 앞의 3곳, 이름순
    assert "score" not in json.dumps(back["candidates"]) and "checkoutservice" not in json.dumps(back)  # 정답을 알려 주지 않는다
    assert all({e["caller"], e["callee"]} <= {"adservice", "cartservice", "emailservice"} for e in back["calls_between_candidates"])
    pred = json.loads((tmp_path / "out" / "preds.jsonl").read_text())
    assert pred["ranks"] == ["cartservice"] and pred["stop_reason"] == "submit" and len(seen) == 2  # 두 번째는 받는다


def test_review_does_not_change_anything_before_the_first_answer(tmp_path):
    flags = ["--overview", "2", "--hide-truth", "--decoys", "2"]
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    plain, _ = run(tmp_path / "a", [("rank_anomalies", {"modality": "metrics"})], *flags)
    reviewed, _ = run(tmp_path / "b", [("rank_anomalies", {"modality": "metrics"}), ANSWER], *flags, "--review")
    # main()을 한 프로세스에서 두 번 불러 도구가 겹쳐 등록되므로, 도구 목록은 겹친 것을 빼고 비교한다
    tools = lambda request: list({t["function"]["name"]: t for t in request["tools"]}.values())
    assert [r["messages"] for r in reviewed[:2]] == [r["messages"] for r in plain[:2]] and len(plain) == 2
    assert tools(reviewed[0]) == tools(plain[0]) == plain[0]["tools"]


def test_review_accepts_on_the_final_turn_and_ignores_malformed_answers(tmp_path):
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    run(tmp_path / "a", [("describe_case", {}), ANSWER], "--review", "--max-steps", "1")
    pred = json.loads((tmp_path / "a" / "out" / "preds.jsonl").read_text())
    assert pred["stop_reason"] == "submit" and pred["ranks"][0] == "emailservice_cpu"
    _, results = run(tmp_path / "b", [("submit", {"ranks": ["nothing"]}), ANSWER], "--review")
    assert "error" in results[0] and results[1]["accepted"] is False  # 형식 오류는 되묻기 기회를 쓰지 않는다


def test_conflicting_options_are_refused(tmp_path):
    for flags in (["--no-ranking", "--decoys", "1"], ["--promote-truth", "--decoys", "1"], ["--no-ranking", "--warn-omission"]):
        with pytest.raises(SystemExit):
            run(tmp_path, [], *flags)
