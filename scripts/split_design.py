"""개발셋 258개를 설계용(기록을 읽고 고침)과 선택용(점수만 봄)으로 나눈다. API 호출 없음.

    python scripts/split_design.py      # splits/[<데이터셋>/]design.txt, select.txt

- 단위는 (시스템, 서비스, 장애) 조합이다. RE1-OB와 RE2-OB처럼 시스템이 같은 데이터셋에 걸친 조합도 한쪽에만 간다.
- 정답 라벨의 조합과 개수만 본다. Agent의 점수는 보지 않는다.
- 이미 기록을 자세히 읽은 케이스(READ)의 조합은 설계용에 넣는다.
- 무작위 분할 2,000개 중 데이터셋별 설계용 비율이 1/3에 가장 가까운 것을 고른다.
"""
import random
from collections import defaultdict
from pathlib import Path

from aggregate import DATASETS, jsonl

SEED = 20261224
READ = {"re2-ob-0033"}

combos = defaultdict(list)
for ds in DATASETS:
    for a in jsonl(f"agent_tasks/{ds}.dev.answers.jsonl"):
        combos[ds[-2:], a["service"], a["fault"]].append((ds, a["case_id"]))
size = {ds: sum(d == ds for v in combos.values() for d, _ in v) for ds in DATASETS}
forced = {k for k, v in combos.items() if READ & {c for _, c in v}}
rest = sorted(set(combos) - forced)


def loss(design):
    n = defaultdict(int)
    for k in design:
        for ds, _ in combos[k]:
            n[ds] += 1
    return sum((n[ds] - size[ds] / 3) ** 2 / size[ds] for ds in DATASETS)


rng = random.Random(SEED)
tries = []
for _ in range(2000):
    rng.shuffle(rest)
    design = set(forced)
    for k in rest:  # 1/3에 가까워지는 동안만 담는다
        if loss(design | {k}) < loss(design):
            design.add(k)
    tries.append((loss(design), sorted(design)))
design = set(min(tries)[1])

for ds in DATASETS:
    folder = Path("splits") if ds == "re2-ob" else Path("splits") / ds
    parts = {"design": [], "select": []}
    for k, v in combos.items():
        parts["design" if k in design else "select"] += [c for d, c in v if d == ds]
    dev = set((folder / "dev.txt").read_text(encoding="utf-8").split())
    assert not set(parts["design"]) & set(parts["select"]) and set(parts["design"] + parts["select"]) == dev
    for name, ids in parts.items():
        (folder / f"{name}.txt").write_text("\n".join(sorted(ids)) + "\n", encoding="utf-8", newline="\n")
    print(f"{ds:7} 설계용 {len(parts['design']):3}  선택용 {len(parts['select']):3}")
n = sum(len(combos[k]) for k in design)
print(f"합계    설계용 {n} ({len(design)}조합)  선택용 {sum(size.values()) - n} ({len(combos) - len(design)}조합)")
