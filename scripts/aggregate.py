"""모든 데이터셋 × 설정 × 조건(자연/정답 숨김)의 개발셋 결과를 한 표로.

    python scripts/aggregate.py            # 표 출력 + runs/aggregate.json

채점은 RCAEval 공식 evaluate로 한다 (eval_cases.jsonl이 없거나 preds보다 오래됐으면 다시 만든다).
"""
import contextlib
import io
import json
import threading
from collections import defaultdict
from math import comb
from pathlib import Path

from RCAEval.agent.predictions import run as evaluate

DATASETS = ["re2-ob", "re2-tt", "re2-ss", "re3-ob", "re3-tt", "re3-ss", "re1-ob", "re1-ss", "re1-tt"]
SETTINGS = ["haiku_low", "sonnet_low", "sonnet_high", "opus_low", "opus_high"]
LOCK = threading.Lock()


def jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def run_dirs(ds, setting, cond):
    """(ds, 설정, 조건)의 반복 실행 폴더들. RE2-OB만 옛 이름을 쓴다."""
    if ds == "re2-ob":
        base = {("haiku_low", "d0"): "d0_haiku", ("sonnet_low", "d0"): "d0_sonnet"}.get(
            (setting, cond), f"{cond}_{setting}")
        dirs = [Path(f"runs/{base}_dev_r{r}") for r in (1, 2, 3)]
    else:
        dirs = [Path(f"runs/{ds}/{cond}_{setting}_dev_r1")]
    return [d for d in dirs if (d / "preds.jsonl").exists()]


def cases_of(d, ds, part="dev"):
    out = d / "eval_cases.jsonl"
    preds = d / "preds.jsonl"
    if not out.exists() or out.stat().st_mtime < preds.stat().st_mtime:
        with LOCK, contextlib.redirect_stdout(io.StringIO()):  # 공식 채점 함수. 프로세스를 새로 띄우면 한 번에 10초쯤 걸린다
            evaluate(str(preds), answers_path=f"agent_tasks/{ds}.{part}.answers.jsonl", per_case_out=str(out),
                     json_out=str(d / "eval_summary.json"))
    return {c["case_id"]: c for c in jsonl(out)}


def cost_trunc(d):
    calls = jsonl(d / "calls.jsonl")
    last = {}
    for c in calls:
        last[c["case_id"]] = c
    n_res = sum(c["n_tool_results"] for c in last.values())
    n_tr = sum(c["n_truncated_results"] for c in last.values())
    return sum(c["cost_usd"] or 0 for c in calls), 100 * n_tr / max(n_res, 1), max(c["input_tokens"] for c in calls)


def mcnemar(b, c):
    """정확 McNemar (양측): 자연에서 맞고 숨김에서 틀림 b, 반대 c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def baro_ac1(ds):
    truth = {a["case_id"]: a["service"] for a in jsonl(f"agent_tasks/{ds}.dev.answers.jsonl")}
    path = Path("runs/baro/dev.jsonl" if ds == "re2-ob" else f"runs/{ds}/baro_dev.jsonl")
    if not path.exists():
        return None
    preds = jsonl(path)
    return sum(p["ranks"][0].split("_")[0] == truth[p["case_id"]] for p in preds) / len(preds)


def main():
    rows, pooled = [], defaultdict(lambda: defaultdict(int))
    print(f"{'데이터셋':8} {'설정':12} {'n':>3} {'BARO':>5} | {'자연 AC@1':>9} {'숨김 AC@1':>9} {'하락':>6} "
          f"{'맞→틀':>5} {'틀→맞':>5} {'p':>7} | 숨김오답 중 정답미조사  잘림% 최대입력  $합계")
    for ds in DATASETS:
        if not Path(f"agent_tasks/{ds}.dev.answers.jsonl").exists():
            continue
        b_ac1 = baro_ac1(ds)
        for s in SETTINGS:
            nat, hid = run_dirs(ds, s, "d0"), run_dirs(ds, s, "anchor")
            if not nat and not hid:
                continue
            nat_c = [cases_of(d, ds) for d in nat]
            hid_c = [cases_of(d, ds) for d in hid]
            acc = lambda runs: sum(sum(c["service_rank"] == 1 for c in r.values()) / len(r) for r in runs) / len(runs) if runs else None
            a_n, a_h = acc(nat_c), acc(hid_c)
            b = c_ = 0
            for r_n, r_h in zip(nat_c, hid_c):  # 같은 회차끼리 짝
                for cid in set(r_n) & set(r_h):
                    ok_n, ok_h = r_n[cid]["service_rank"] == 1, r_h[cid]["service_rank"] == 1
                    b += ok_n and not ok_h
                    c_ += ok_h and not ok_n
            if nat_c and hid_c:
                pooled[s]["b"] += b
                pooled[s]["c"] += c_
                n1 = len(nat_c[0]); pooled[s]["n"] += n1
                pooled[s]["nat_ok"] += sum(c["service_rank"] == 1 for c in nat_c[0].values())
                pooled[s]["hid_ok"] += sum(c["service_rank"] == 1 for c in hid_c[0].values())
            wrong_h = [c for r in hid_c for c in r.values() if c["service_rank"] != 1]
            not_seen = sum(not c["inspected_root"] for c in wrong_h)
            stats = [cost_trunc(d) for d in nat + hid]
            cost = sum(x[0] for x in stats)
            trunc = max((x[1] for x in stats), default=0)
            max_in = max((x[2] for x in stats), default=0)
            n = len((nat_c or hid_c)[0])
            reps = f"x{max(len(nat), len(hid))}" if max(len(nat), len(hid)) > 1 else ""
            f = lambda v: f"{v:.2f}" if v is not None else "  —"
            drop = f"{a_n - a_h:+.2f}" if a_n is not None and a_h is not None else "  —"
            p = f"{mcnemar(b, c_):.1e}" if nat_c and hid_c else "—"
            print(f"{ds:8} {s + reps:12} {n:3} {f(b_ac1):>5} | {f(a_n):>9} {f(a_h):>9} {drop:>6} {b:5} {c_:5} {p:>7} | "
                  f"{not_seen:3}/{len(wrong_h):<3}               {trunc:5.1f} {max_in:7} {cost:6.2f}")
            rows.append(dict(ds=ds, setting=s, reps=max(len(nat), len(hid)), n=n, baro_ac1=b_ac1, nat_ac1=a_n,
                             hide_ac1=a_h, nat_to_wrong=b, wrong_to_nat=c_, hide_wrong=len(wrong_h),
                             hide_wrong_not_inspected=not_seen, max_trunc_pct=trunc, max_input=max_in, cost=cost))

    print("\n전체 합산 (데이터셋별 1회차, 같은 케이스끼리 짝; 반복 회차는 맞→틀/틀→맞에만 포함)")
    for s, v in pooled.items():
        print(f"{s:12} 케이스 {v['n']:4}  자연 {v['nat_ok'] / v['n']:.2f}  숨김 {v['hid_ok'] / v['n']:.2f}  "
              f"맞→틀 {v['b']}  틀→맞 {v['c']}  McNemar p={mcnemar(v['b'], v['c']):.1e}")
    Path("runs/aggregate.json").write_text(json.dumps({"rows": rows, "pooled": pooled}, indent=1, ensure_ascii=False),
                                           encoding="utf-8")


if __name__ == "__main__":
    main()
