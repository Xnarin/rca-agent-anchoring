"""개발/평가 데이터 분할 (기획안 §5).

(서비스, 장애) 조합 30개를 단위로 나눈다. 같은 조합의 반복 3회는 항상 같은 쪽에 간다.
개발 10조합(30케이스): 서비스마다 정확히 2조합, 장애 유형마다 1~2조합.

    python scripts/split.py agent_tasks/re2-ob.answers.jsonl splits
"""
import json
import random
import sys
from collections import Counter
from pathlib import Path

SEED = 20261218

answers_path, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
answers = [json.loads(line) for line in answers_path.read_text(encoding="utf-8").splitlines() if line.strip()]

services = sorted({a["service"] for a in answers})
faults = sorted({a["fault"] for a in answers})
assert (len(services), len(faults), len(answers)) == (5, 6, 90), (services, faults, len(answers))

rng = random.Random(SEED)
rng.shuffle(services)
rng.shuffle(faults)
# 서비스 i에 장애 (2i, 2i+1) mod 6 → 서비스마다 2개, 장애 4종은 2개·2종은 1개
dev_groups = {(s, faults[(2 * i + k) % 6]) for i, s in enumerate(services) for k in (0, 1)}

dev = sorted(a["case_id"] for a in answers if (a["service"], a["fault"]) in dev_groups)
eval_ = sorted(a["case_id"] for a in answers if (a["service"], a["fault"]) not in dev_groups)

# 누수 검사: 같은 조합이 양쪽에 걸치지 않는다
group_of = {a["case_id"]: (a["service"], a["fault"]) for a in answers}
assert not {group_of[c] for c in dev} & {group_of[c] for c in eval_}
assert (len(dev), len(eval_)) == (30, 60)
assert set(Counter(s for s, _ in dev_groups).values()) == {2}
assert sorted(Counter(f for _, f in dev_groups).values()) == [1, 1, 2, 2, 2, 2]

out_dir.mkdir(exist_ok=True)
(out_dir / "dev.txt").write_text("\n".join(dev) + "\n", encoding="utf-8", newline="\n")
(out_dir / "eval.txt").write_text("\n".join(eval_) + "\n", encoding="utf-8", newline="\n")
# 분할별 정답 파일 (evaluate --answers 용). 원본 정답 옆에 두고 git에 올리지 않는다
for name, ids in (("dev", set(dev)), ("eval", set(eval_))):
    lines = [json.dumps(a) for a in answers if a["case_id"] in ids]
    answers_path.with_name(answers_path.name.replace(".answers", f".{name}.answers")).write_text(
        "\n".join(lines) + "\n", encoding="utf-8", newline="\n")
print(f"seed {SEED}: dev {len(dev)}케이스, eval {len(eval_)}케이스")
for s, f in sorted(dev_groups):
    print(f"  dev  {s:<24} {f}")
