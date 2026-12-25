"""3주차 실행 계획. 기본은 계획과 예상 비용만 보여 준다. --go를 붙여야 API를 쓴다.

    python scripts/week3.py smoke          # 실험군마다 설계용 5문제 (5개 데이터셋에서 1개씩)
    python scripts/week3.py stage1         # 원인 확인: 개발 258문제
    python scripts/week3.py stage2         # 고치기: 설계용 82문제, 장치의 지금 판(VERSION)
    python scripts/week3.py stage3         # 고르기: 선택용 176문제, STAGE3의 장치와 D0 확인
    python scripts/week3.py stage4         # 고정 전 점검: 선택용 176문제, 최종 장치 × (정답 승격, 미끼만 숨김)
    python scripts/week3.py eval           # 5주차 평가: 평가셋 477문제. 코드를 고정한 뒤 한 번만
    python scripts/week3.py stage1 --go    # 실제 실행. 멈춰도 다시 돌리면 끝난 문제는 건너뛴다

결과: runs/w3/<실험군>/r<회차>/<데이터셋>/  (smoke는 runs/w3_smoke/)
"""
import argparse
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from aggregate import DATASETS, jsonl

MAIN = ["--hide-truth", "--decoys", "2"]  # 주 조건
VERSION = {"m0": 2, "m1": 2, "m3": 1, "m0h": 2}  # 장치를 고치면 여기 판 번호를 올린다. 결과 폴더 이름이 되어 예전 판과 섞이지 않는다
ARMS = {  # 이름: (추가 옵션, effort, 케이스당 예상 $)
    "d0-main": (MAIN, "low", .003),
    "d0-decoy": (["--decoys", "1"], "low", .003),
    "c1": (["--no-ranking"], "low", .003),
    "c2-main": (MAIN, "high", .009),
    "c2-nat": ([], "high", .007),
    "m0-main": (["--overview", str(VERSION["m0"]), *MAIN], "low", .004),
    "m0-nat": (["--overview", str(VERSION["m0"])], "low", .004),
    "m1-main": (["--warn-omission", str(VERSION["m1"]), *MAIN], "low", .004),
    "m1-nat": (["--warn-omission", str(VERSION["m1"])], "low", .004),
}
M3 = ["--overview", str(VERSION["m0"]), "--review", str(VERSION["m3"])]  # M3는 M0 위에 올린다
ARMS |= {"m3-main": ([*M3, *MAIN], "low", .004), "m3-nat": (M3, "low", .004)}
# M0 + effort 높음. 판 번호는 M0의 것을 따른다. M3 결과를 본 뒤 추가했다 (2026-12-25)
ARMS |= {f"m0h-{c}": (ARMS[f"m0-{c}"][0], "high", .007) for c in ("main", "nat")}
ARMS["d0b-main"] = ARMS["d0-main"]  # 3단계 날에 D0를 다시 잰다. 1단계 D0와 섞이지 않게 이름을 나눈다
FINAL = ["--overview", str(VERSION["m0h"])]  # 최종 장치 (2026-12-25, 3단계 통과). effort 높음과 함께 쓴다
ARMS |= {"m0h-promo": ([*FINAL, "--promote-truth"], "high", .005), "m0h-decoy": ([*FINAL, "--decoys", "1"], "high", .005)}
STAGE3 = ("m0h", "m0", "m1")  # M3는 2단계에서 버렸다
STAGE1 = {"d0-main": 3, "c1": 3, "d0-decoy": 1, "c2-main": 1, "c2-nat": 1}
ARMS |= {"d0-nat": ([], "low", .002)}
EVAL = {"m0h-main": 3, "m0h-nat": 3, "d0-main": 3, "d0-nat": 3, "c1": 3, "c2-main": 3}
SMOKE_DS = ["re2-ob", "re2-tt", "re2-ss", "re3-ob", "re1-tt"]


def split_file(ds, name):
    return (Path("splits") if ds == "re2-ob" else Path("splits") / ds) / f"{name}.txt"


def plan(stage):
    """(실험군, 회차, 데이터셋, 케이스 파일, 케이스 수, 결과 폴더). 회차마다 실험군을 번갈아 돌려 시간대 차이를 줄인다."""
    if stage == "smoke":
        return [(a, 1, ds, split_file(ds, "design"), 1, Path(f"runs/w3_smoke/{a}/r1/{ds}")) for a in ARMS for ds in SMOKE_DS]
    if stage == "stage2":
        return [(f"{d}-{cond}", 1, ds, split_file(ds, "design"), len(split_file(ds, "design").read_text().split()),
                 Path(f"runs/w3/{d}v{v}-{cond}/r1/{ds}")) for ds in DATASETS for d, v in VERSION.items() for cond in ("main", "nat")]
    if stage == "eval":
        return [(a, r, ds, split_file(ds, "eval"), len(split_file(ds, "eval").read_text().split()),
                 Path(f"runs/w5/{a.replace('m0h', 'm0hv' + str(VERSION['m0h']))}/r{r}/{ds}"))
                for r in (1, 2, 3) for ds in DATASETS for a, reps in EVAL.items() if r <= reps]
    if stage == "stage4":
        return [(a, 1, ds, split_file(ds, "select"), len(split_file(ds, "select").read_text().split()),
                 Path(f"runs/w3/{a.replace('m0h', 'm0hv' + str(VERSION['m0h']))}/r1/{ds}")) for ds in DATASETS for a in ("m0h-promo", "m0h-decoy")]
    if stage == "stage3":  # 2단계 폴더에 이어서 dev 전체를 준다. 끝난 설계용은 건너뛰므로 선택용만 새로 돈다
        size = lambda f: len(f.read_text().split())
        return [job for ds in DATASETS for job in (
            [(f"{d}-{cond}", 1, ds, split_file(ds, "dev"), size(split_file(ds, "dev")), Path(f"runs/w3/{d}v{VERSION[d]}-{cond}/r1/{ds}"))
             for d in STAGE3 for cond in ("main", "nat")]
            + [("d0b-main", 1, ds, split_file(ds, "select"), size(split_file(ds, "select")), Path(f"runs/w3/d0b-main/r1/{ds}"))])]
    return [(a, r, ds, split_file(ds, "dev"), len(split_file(ds, "dev").read_text().split()), Path(f"runs/w3/{a}/r{r}/{ds}"))
            for r in (1, 2, 3) for ds in DATASETS for a, reps in STAGE1.items() if r <= reps]


def done(folder):
    return len(jsonl(folder / "preds.jsonl")) if (folder / "preds.jsonl").exists() else 0


def run(job):
    arm, rep, ds, cases, n, folder = job
    flags, effort, _ = ARMS[arm]
    cmd = [sys.executable, "-m", "context_rca.run", "--arm", arm, "--model", "anthropic/claude-haiku-5-5",
           "--reasoning-effort", effort, "--tasks", f"agent_tasks/{ds}", "--cases", str(cases), "--limit", str(n),
           "--out", str(folder), "--workers", "4", "--max-cost-usd", "1", *flags]
    folder.mkdir(parents=True, exist_ok=True)
    for attempt in range(4):  # 네트워크·호출 한도 오류로 멈추면 남은 문제만 다시. 답을 못 낸 것은 여기 오지 않고 오답으로 남는다
        with open(folder / "run.log", "a", encoding="utf-8") as log:
            if subprocess.run(cmd, stdout=log, stderr=log).returncode == 0 and done(folder) == n:
                break
        time.sleep(60)
    print(f"{arm} r{rep} {ds}: {done(folder)}/{n}", flush=True)
    return done(folder) == n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["smoke", "stage1", "stage2", "stage3", "stage4", "eval"])
    p.add_argument("--go", action="store_true", help="실제로 실행한다 (API 비용 발생)")
    args = p.parse_args()
    todo = [(j, j[4] - done(j[5])) for j in plan(args.stage) if done(j[5]) < j[4]]
    for arm in ARMS:
        n = sum(left for j, left in todo if j[0] == arm)
        if n:
            print(f"{arm:9} {n:5}문제  약 ${n * ARMS[arm][2]:.2f}  {' '.join(ARMS[arm][0])} effort={ARMS[arm][1]}")
    print(f"합계 {sum(n for _, n in todo)}문제, 약 ${sum(n * ARMS[j[0]][2] for j, n in todo):.2f}")
    if args.go:
        with ThreadPoolExecutor(3) as pool:
            ok = list(pool.map(run, [j for j, _ in todo]))
        print("모두 끝남" if all(ok) else "끝나지 않은 실행이 있다. 같은 명령을 다시 돌린다")


if __name__ == "__main__":
    main()
