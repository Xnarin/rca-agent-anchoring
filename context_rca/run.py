"""Agent 실행기.

RCAEval의 기준 Agent 루프(`RCAEval.agent.react.run_case`)를 고치지 않고 그대로 돌린다.
LLM 호출 함수만 감싸서, 호출마다 토큰·비용·컨텍스트 구성을 `calls.jsonl`에 한 줄씩 남긴다
(기준 Agent는 케이스별 합계만 남긴다. 기획안 §13).

    python -m context_rca.run --arm d0 --model gemini/gemini-3.1-flash-lite \
        --cases splits/dev.txt --limit 5 --out runs/d0_dev_pilot
"""
import argparse
import json
import os
import random
import re
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace as NS

from RCAEval.agent import prompt, toolkit
from RCAEval.agent.prompt import PROMPT_VERSION
from RCAEval.agent.react import TOOL_SPECS, litellm_completion, run_tasks
from RCAEval.benchmark.scoring import to_service

sys.path.append(os.path.expanduser("~/tools"))
try:
    from claude_usage import log as log_usage  # 크레딧 장부 ~/.claude_usage.jsonl (사용자 도구)
except ImportError:
    log_usage = None

CASE_RE = re.compile(r"^Case (\S+):")
RANK_HINT = re.compile(r"(?:; use |; see |, )rank_anomalies\(\w+\)")  # 다른 도구의 안내 문구에 남은 순위 도구 이름
OVERVIEW_CHARS = 7500  # 한 쪽의 글자 수. 기준 Agent의 상한 8,000자에 걸려 잘리지 않게


def text(content):
    """캐시 표시가 붙은 메시지는 content가 [{"type": "text", "text": ...}] 모양이라 풀어서 읽는다
    (2026-12-23 전 기록은 이걸 못 풀어 첫 호출의 case_id가 비어 있고, 마지막 도구 결과의 잘림을 세지 못했다)."""
    if isinstance(content, list):
        return "".join(b.get("text", "") for b in content)
    return content or ""


def case_id_of(messages):
    for m in messages:
        if m["role"] == "user":
            match = CASE_RE.match(text(m.get("content")))
            if match:
                return match.group(1)
    return None


def composition(messages, tools=TOOL_SPECS):
    """입력을 부분별 글자 수로 나눈다. 토큰 총합은 API usage가 정확하고, 이건 비율을 보기 위한 것."""
    parts = {"system": 0, "tool_specs": len(json.dumps(tools)), "case": 0, "assistant": 0, "tool": 0, "nudge": 0}
    for m in messages:
        content = text(m.get("content"))
        n = len(content) + (len(json.dumps(m["tool_calls"])) if m.get("tool_calls") else 0)
        role = m["role"]
        if role == "user":
            role = "case" if CASE_RE.match(content) else "nudge"
        parts[role] = parts.get(role, 0) + n
    return parts


def usage_fields(response):
    u = getattr(response, "usage", None)
    prompt_details = getattr(u, "prompt_tokens_details", None)
    completion_details = getattr(u, "completion_tokens_details", None)
    return {
        "input_tokens": int(getattr(u, "prompt_tokens", 0) or 0),
        "cached_tokens": int(getattr(prompt_details, "cached_tokens", 0) or 0),
        "output_tokens": int(getattr(u, "completion_tokens", 0) or 0),
        "reasoning_tokens": int(getattr(completion_details, "reasoning_tokens", 0) or 0),
    }


def cost_of(response):
    try:
        import litellm

        return float(litellm.completion_cost(completion_response=response))
    except Exception:
        return None


def mask_old_tool_results(messages, keep):
    """D1 (observation masking): 최근 keep개 도구 결과만 두고, 그 전 결과는 한 줄 표시로 바꾼다."""
    calls = {tc["id"]: tc["function"] for m in messages for tc in (m.get("tool_calls") or [])}
    tool_idx = [i for i, m in enumerate(messages) if m["role"] == "tool"]
    old = set(tool_idx[: max(len(tool_idx) - keep, 0)])
    masked = []
    for i, m in enumerate(messages):
        if i in old:
            f = calls.get(m.get("tool_call_id"), {})
            m = {**m, "content": f"[omitted: result of {f.get('name')}({f.get('arguments')}). "
                                 "Call the tool again if you need it.]"}
        masked.append(m)
    return masked


def set_tool_budget(max_chars=None, top_k=None):
    """D0-예산: 도구 결과 글자 상한(기본 8000)과 기본 top_k/limit(기본 20)을 바꾼다. 프로세스 전체에 적용."""
    if max_chars:
        cap = toolkit.cap
        toolkit.cap = lambda result, limit=None: cap(result, max_chars)
    if top_k:
        call = toolkit.CaseToolkit.call
        sized = {t["name"]: {"top_k", "limit"} & set(t["parameters"]["properties"]) for t in toolkit.TOOLS}

        def call_with_default(self, name, args=None):
            args = dict(args or {})
            for key in sized.get(name, ()):
                args.setdefault(key, top_k)
            return call(self, name, args)

        toolkit.CaseToolkit.call = call_with_default


def ledger_view(response):
    """claude_usage.log는 Anthropic SDK 응답 모양을 받는다. LiteLLM 응답을 그 모양으로 옮긴다.
    LiteLLM의 prompt_tokens에는 캐시 읽기·쓰기 토큰이 포함돼 있어서 빼 준다."""
    u = response.usage
    cr = getattr(u, "cache_read_input_tokens", 0) or 0
    cw = getattr(u, "cache_creation_input_tokens", 0) or 0
    return NS(model=str(response.model).split("/")[-1],
              usage=NS(input_tokens=u.prompt_tokens - cr - cw, output_tokens=u.completion_tokens,
                       cache_read_input_tokens=cr, cache_creation_input_tokens=cw))


def hide_truth(ranked, service):
    """정답 서비스의 행을 모두 뺀다. 공식 채점처럼 user-db는 user로 본다
    (2026-12-21 실행은 *-db 행을 남겼다: Sock Shop 개발 85케이스 중 72개가 해당)."""
    return [r for r in ranked if to_service(r["name"]) != service]


def promote_truth(ranked, service):
    """정답 서비스의 가장 높은 행을 1등으로 올린다. 점수 열은 그대로 두고 이름만 옮겨서 순위가 자연스럽게 내림차순이다."""
    i = next((i for i, r in enumerate(ranked) if service_of(r) == service), None)
    if i is None:
        raise RuntimeError(f"순위 100등 안에 정답 서비스({service})가 없어 승격할 수 없다")
    names = [r["name"] for r in [ranked[i]] + ranked[:i] + ranked[i + 1:]]
    return [{**r, "name": n} for r, n in zip(ranked, names)]


def service_of(row):
    return row["name"].split("_")[0]


def pick_decoys(case_id, shown, truth, k):
    """미끼: 메트릭 순위 100등 안에 보이는 무고한 서비스 k개. 케이스 ID가 시드라 모든 실험군·반복이 같은 미끼를 쓴다.
    frontend는 트레이스 순위에서 이름이 frontendservice로 달라져 덜 지워지므로 쓰지 않는다."""
    pool = sorted(set(shown) - {truth, "frontend"})
    return random.Random(case_id).sample(pool, min(k, len(pool)))


def rewrite_rankings(answers_path, rewrite, modalities=None, n_decoys=0):
    """rank_anomalies 결과를 rewrite(ranked, 정답 서비스)로 바꾼다 (modalities가 없으면 모든 modality).
    n_decoys개의 무고한 서비스도 모든 순위에서 함께 뺀다.
    정답은 실행기(실험자)만 읽고, Agent에게는 보이지 않는다. 다른 도구는 그대로라 직접 조사하면 찾을 수 있다."""
    lines = Path(answers_path).read_text(encoding="utf-8").splitlines()
    truth = {a["case_id"]: a["service"] for a in map(json.loads, filter(str.strip, lines))}
    orig = toolkit.CaseToolkit.rank_anomalies

    def decoys_of(self):
        if "decoys" not in self._cache:
            shown = {to_service(r["name"]) for r in orig(self, "metrics", 100)["ranked"]}
            shown &= {to_service(s.lower()) for s in self.task["candidate_services"]}
            self._cache["decoys"] = set(pick_decoys(self.task["case_id"], shown, truth[self.task["case_id"]], n_decoys))
        return self._cache["decoys"]

    def ranked(self, modality="metrics", top_k=None):
        if modalities and modality not in modalities:
            return orig(self, modality, top_k)
        k = toolkit.clamp(top_k, 20, 1, 100)
        result = orig(self, modality, 100)
        rows = rewrite(result["ranked"], truth[self.task["case_id"]])
        if n_decoys:
            rows = [r for r in rows if to_service(r["name"]) not in decoys_of(self)]
        return {**result, "ranked": rows[:k], "n_series": result["n_series"] - (len(result["ranked"]) - len(rows))}

    toolkit.CaseToolkit.rank_anomalies = ranked


def remove_ranking_tool():
    """C1: 순위 도구를 목록에서 빼고, 호출도 막고, 다른 도구의 안내 문구에서도 이름을 지운다. 프로세스 전체에 적용."""
    toolkit.TOOLS = [t for t in toolkit.TOOLS if t["name"] != "rank_anomalies"]
    toolkit.TOOL_NAMES = [t["name"] for t in toolkit.TOOLS]
    for name in ("describe_case", "trace_summary"):
        orig = getattr(toolkit.CaseToolkit, name)

        def scrubbed(self, *args, _orig=orig, **kwargs):
            return json.loads(RANK_HINT.sub("", json.dumps(_orig(self, *args, **kwargs), default=str)))

        setattr(toolkit.CaseToolkit, name, scrubbed)


OVERVIEW_TOOL = {
    "name": "service_overview",
    "description": (
        "Every service's metrics as [mean before, mean after] the inject time, services in alphabetical "
        "order. No score or ranking. Large systems are split into pages."
    ),
    "parameters": {"type": "object", "properties": {
        "page": {"type": "integer", "description": "Page number (default 1)."},
    }},
}


def overview_rows(self):
    """서비스마다 지표의 [장애 전 평균, 후 평균]."""
    data = self.standard_metrics()
    after = data["time"] >= self.inject_time
    b, a = data[~after].mean(), data[after].mean()
    rows = {}
    for column in sorted(c for c in data.columns if c != "time"):
        service, _, indicator = column.partition("_")
        rows.setdefault(service, {"service": service})[indicator] = [float(f"{x[column]:.3g}") for x in (b, a)]
    return rows


def service_overview(self, page=None):
    """M0: 서비스 이름순, 지표마다 장애 전 평균과 후 평균. 점수·순위·강조 표시가 없다."""
    rows = overview_rows(self)
    pages, size = [[]], 0
    for service in sorted(rows):
        n = len(json.dumps(rows[service])) + 2
        if pages[-1] and size + n > OVERVIEW_CHARS:
            pages.append([])
            size = 0
        pages[-1].append(rows[service])
        size += n
    page = toolkit.clamp(page, 1, 1, len(pages))
    return {"services": pages[page - 1], "page": page, "n_pages": len(pages), "n_services": len(rows)}


def add_overview_tool():
    toolkit.CaseToolkit.service_overview = service_overview
    toolkit.TOOLS = toolkit.TOOLS[:-1] + [OVERVIEW_TOOL] + toolkit.TOOLS[-1:]  # submit은 마지막에 둔다
    toolkit.TOOL_NAMES = [t["name"] for t in toolkit.TOOLS]


REVIEW_TOP = 3  # 되물을 때 나란히 보여 줄 서비스 수
REVIEW_TEXT = {
    1: "Not accepted yet. The failure started in one service, and other services may only feel it. For each service in "
       "candidates, decide whether the failure starts there or whether it only feels another service's failure. "
       "Slowness spreads both ways: a caller gets slow when a service it calls fails, and a healthy service can look "
       "slow when its caller or the network between them fails. An anomaly score says how unusual a series is, not "
       "where the failure started. Check any evidence you still need, then call submit again. Keep your ranking if "
       "the evidence supports it.",
}


def add_submit_review(version, final_cases):
    """M3: 첫 제출을 한 번 돌려보내며 원인인지 결과인지 묻는다. 점수·순위·정답은 쓰지 않는다.
    final_cases에 든 케이스(마지막 턴)는 바로 받는다. 그때 돌려보내면 미제출이 되기 때문이다."""
    accept = toolkit.CaseToolkit.submit

    def submit(self, ranks, reasoning=None):
        result = accept(self, ranks, reasoning)  # 형식이 틀린 답은 여기서 기준 Agent와 같은 오류가 난다
        if getattr(self, "reviewed", False) or self.task["case_id"] in final_cases:
            return result
        self.reviewed = True
        # 서비스 이름에는 밑줄이 없다. 후보는 이름순으로 보여 줘서 Agent의 순서를 되풀이하지 않는다
        names = sorted(list(dict.fromkeys(r.partition("_")[0] for r in self.submission["ranks"]))[:REVIEW_TOP])
        self.submission = None
        rows = overview_rows(self)
        try:
            calls = [e for e in self.call_graph()["edges"] if {e["caller"], e["callee"]} <= set(names)]
        except toolkit.ToolError:
            calls = "this case has no traces"
        return {"accepted": False, "message": REVIEW_TEXT[version],
                "candidates": [rows.get(n, {"service": n}) for n in names],
                "values": "[mean before, mean after] the inject time", "calls_between_candidates": calls}

    toolkit.CaseToolkit.submit = submit


# 장치 문구의 판(1, 2, ...). 고친 이유는 실험일지.md에 있다. 예전 판도 남겨 두어 다시 돌릴 수 있게 한다
OVERVIEW_TEXT = {
    1: "service_overview shows every service's metrics before and after the inject time.",
    2: "Before you submit, call service_overview: it shows every service's metrics before and after the inject time.",
}
OMISSION_TEXT = {
    1: "The ranking may omit the true root cause entirely. Compare it with candidate_services, "
       "and check services that the ranking does not show.",
    2: "The ranking may omit the true root cause entirely. Before you submit, use get_metric to check at least three "
       "services from candidate_services that the ranking does not show (all of them if fewer than three).",
}


def arm_prompt(no_ranking=False, overview=0, warn_omission=0):
    """기준 프롬프트(v2)에서 필요한 문장만 바꾼 프롬프트를 등록하고 그 버전 이름을 돌려준다. 다 끄면 기준 그대로."""
    version, text_ = PROMPT_VERSION, prompt.system_prompt()

    def swap(old, new):
        nonlocal text_
        assert text_.count(old) == 1, f"기준 프롬프트가 바뀌었다: {old!r}"
        text_ = text_.replace(old, new)

    if no_ranking:
        version += "+no_ranking"
        swap("2. Call rank_anomalies on each available modality (metrics, logs, trace_latency, trace_errors) to "
             "find what changed after the inject time.",
             "2. Find what changed after the inject time with get_metric, trace_summary and search_logs.")
        swap("Do not trust a single ranking. Anomaly scores are noisy: some series move in every incident "
             "whatever the fault, so a high score alone is not proof.",
             "Metrics are noisy: some series move in every incident whatever the fault, so a change alone is not proof.")
    if overview:
        version += "+overview" + (str(overview) if overview > 1 else "")
        swap("\n3. ", f" {OVERVIEW_TEXT[overview]}\n3. ")
    if warn_omission:
        version += "+warn_omission" + (str(warn_omission) if warn_omission > 1 else "")
        swap("\n4. ", f" {OMISSION_TEXT[warn_omission]}\n4. ")
    prompt.SYSTEM_PROMPTS[version] = text_
    return version


def logged_completion(completion, log_path, meta, extra_kwargs, mask_keep=None, final_submit_only=False, tools=None,
                      final_cases=None):
    """completion을 감싼다: 호출마다 calls.jsonl에 한 줄. 여러 케이스를 병렬로 돌려도 안전하다.
    tools를 주면 기준 도구 목록 대신 보낸다 (공용 목록 TOOL_SPECS는 고치지 않는다).
    final_cases에는 마지막 턴에 들어간 케이스를 적는다."""
    lock = threading.Lock()

    def call(**kwargs):
        if mask_keep:
            kwargs["messages"] = mask_old_tool_results(kwargs["messages"], mask_keep)
        if tools:
            kwargs["tools"] = tools
        if final_submit_only and "tool_choice" in kwargs:
            # Sonnet/Opus 5.5는 강제 tool_choice를 auto로 낮추므로, 마지막 턴엔 submit만 남긴다
            kwargs["tools"] = [t for t in kwargs["tools"] if t["function"]["name"] == "submit"]
        messages = kwargs["messages"]
        if final_cases is not None and "tool_choice" in kwargs:
            final_cases.add(case_id_of(messages))
        tool_results = [text(m.get("content")) for m in messages if m["role"] == "tool"]
        started = time.time()
        response = completion(**kwargs, **extra_kwargs)
        if log_usage and "claude" in str(getattr(response, "model", "")):
            log_usage(ledger_view(response), "context-rca")
        message = response.choices[0].message
        record = {
            **meta,
            "case_id": case_id_of(messages),
            "turn": sum(m["role"] == "assistant" for m in messages) + 1,
            "final_turn": "tool_choice" in kwargs,
            "latency_s": round(time.time() - started, 3),
            **usage_fields(response),
            "cost_usd": cost_of(response),
            "chars": composition(messages, kwargs["tools"]),
            "n_tool_results": len(tool_results),
            "n_truncated_results": sum('"truncated": true' in r for r in tool_results),
            "tool_calls_out": [tc.function.name for tc in (getattr(message, "tool_calls", None) or [])],
        }
        with lock, open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return response

    return call


def load_dotenv(path=Path(".env")):
    """KEY=VALUE 줄을 환경변수로. 이미 있는 값은 덮어쓰지 않는다. .env는 .gitignore에 있다."""
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.strip().partition("=")
            if sep and not key.startswith("#"):
                os.environ.setdefault(key.strip(), value.strip().strip('"'))


def main(argv=None, completion=None):
    load_dotenv()
    p = argparse.ArgumentParser()
    p.add_argument("--arm", required=True, help="실험군 이름, 예: d0")
    p.add_argument("--model", required=True)
    p.add_argument("--tasks", default="agent_tasks/re2-ob")
    p.add_argument("--cases", required=True, help="케이스 ID 목록 파일 (splits/dev.txt 등)")
    p.add_argument("--limit", type=int, help="앞에서 n개만 (시험 실행용)")
    p.add_argument("--out", required=True, help="결과 폴더")
    p.add_argument("--max-steps", type=int, default=30)
    p.add_argument("--max-cost-usd", type=float, default=0.10)
    p.add_argument("--reasoning-effort", default="minimal", help="LiteLLM reasoning_effort (Gemini thinking_level)")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--mask-keep", type=int, help="D1: 최근 n개 도구 결과만 남기고 나머지는 가린다")
    p.add_argument("--max-chars", type=int, help="D0-예산: 도구 결과 글자 상한 (기본 8000)")
    p.add_argument("--top-k", type=int, help="D0-예산: 기본 top_k/limit (기본 20)")
    manip = p.add_mutually_exclusive_group()
    manip.add_argument("--hide-truth", action="store_true", help="D0-앵커: 순위 도구에서 정답 서비스를 뺀다")
    manip.add_argument("--promote-truth", action="store_true", help="정답 승격: 메트릭 순위에서 정답 서비스를 1등으로")
    p.add_argument("--decoys", type=int, default=0, help="무고한 서비스 n개도 순위에서 뺀다 (주 조건: --hide-truth --decoys 2)")
    p.add_argument("--no-ranking", action="store_true", help="C1: 순위 도구를 없앤다")
    p.add_argument("--overview", type=int, nargs="?", const=1, default=0, choices=sorted(OVERVIEW_TEXT), help="M0: service_overview 도구를 더한다. 숫자는 문구의 판")
    p.add_argument("--warn-omission", type=int, nargs="?", const=1, default=0, choices=sorted(OMISSION_TEXT), help="M1: 순위에 원인이 빠져 있을 수 있다고 알린다. 숫자는 문구의 판")
    p.add_argument("--review", type=int, nargs="?", const=1, default=0, choices=sorted(REVIEW_TEXT), help="M3: 첫 제출을 한 번 돌려보내 원인인지 결과인지 묻는다. 숫자는 문구의 판")
    p.add_argument("--final-submit-only", action="store_true", help="마지막 턴엔 submit 도구만 준다 (P1용)")
    args = p.parse_args(argv)
    if args.no_ranking and (args.hide_truth or args.promote_truth or args.decoys or args.warn_omission):
        p.error("--no-ranking은 순위를 바꾸거나 순위를 말하는 옵션과 함께 쓸 수 없다")
    if args.promote_truth and args.decoys:
        p.error("--promote-truth와 --decoys는 함께 쓸 수 없다")

    cases = Path(args.cases).read_text(encoding="utf-8").split()
    if args.limit:
        cases = cases[: args.limit]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    prompt_version = arm_prompt(args.no_ranking, args.overview, args.warn_omission)
    meta = {"arm": args.arm, "model": args.model, "prompt_version": prompt_version,
            "reasoning_effort": args.reasoning_effort, "mask_keep": args.mask_keep,
            "max_chars": args.max_chars, "top_k": args.top_k, "hide_truth": "with_db" if args.hide_truth else False,
            "promote_truth": args.promote_truth, "decoys": args.decoys, "no_ranking": args.no_ranking,
            "overview": args.overview, "warn_omission": args.warn_omission, "review": args.review,
            "final_submit_only": args.final_submit_only}
    (out / "meta.json").write_text(json.dumps({
        **meta, "cases_file": args.cases, "n_cases": len(cases), "max_steps": args.max_steps,
        "max_cost_usd": args.max_cost_usd, "started": datetime.now(timezone.utc).isoformat(),
    }, indent=2), encoding="utf-8")

    set_tool_budget(args.max_chars, args.top_k)
    if args.hide_truth or args.decoys:
        rewrite_rankings(args.tasks + ".answers.jsonl", hide_truth if args.hide_truth else lambda rows, _: rows,
                         n_decoys=args.decoys)
    if args.promote_truth:
        rewrite_rankings(args.tasks + ".answers.jsonl", promote_truth, {"metrics"})
    if args.no_ranking:
        remove_ranking_tool()
    if args.overview:
        add_overview_tool()
    final_cases = set()
    if args.review:
        add_submit_review(args.review, final_cases)
    tools = [{"type": "function", "function": t} for t in toolkit.TOOLS] if args.no_ranking or args.overview else None
    extra = {"reasoning_effort": args.reasoning_effort} if args.reasoning_effort else {}
    wrapped = logged_completion(completion or litellm_completion(), out / "calls.jsonl", meta, extra,
                                mask_keep=args.mask_keep, final_submit_only=args.final_submit_only,
                                tools=tools, final_cases=final_cases)
    return run_tasks(args.tasks, args.model, str(out / "preds.jsonl"), cases=cases, workers=args.workers,
                     completion=wrapped, prompt_version=prompt_version, max_steps=args.max_steps, max_cost_usd=args.max_cost_usd)


if __name__ == "__main__":
    main()
