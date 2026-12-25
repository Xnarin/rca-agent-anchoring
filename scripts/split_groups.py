"""작은 데이터셋용 개발/평가 분할: (서비스, 장애) 조합을 섞어 개발셋이 전체의 약 1/3이 될 때까지 담는다.
같은 조합의 반복은 항상 같은 쪽에 간다. (RE2-OB는 scripts/split.py를 쓴다.)

    python scripts/split_groups.py agent_tasks/re3-ob.answers.jsonl splits/re3-ob
"""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

SEED = 20261221
answers_path, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
answers = [json.loads(l) for l in answers_path.read_text(encoding="utf-8").splitlines() if l.strip()]
groups = defaultdict(list)
for a in answers:
    groups[(a["service"], a["fault"])].append(a["case_id"])
keys = sorted(groups)
random.Random(SEED).shuffle(keys)
dev_keys = []
for k in keys:
    if sum(len(groups[d]) for d in dev_keys) >= len(answers) / 3:
        break
    dev_keys.append(k)
dev = sorted(c for k in dev_keys for c in groups[k])
eval_ = sorted(c for k in keys if k not in dev_keys for c in groups[k])
assert not set(dev) & set(eval_) and len(dev) + len(eval_) == len(answers)

out_dir.mkdir(parents=True, exist_ok=True)
for name, ids in (("dev", dev), ("eval", eval_)):
    (out_dir / f"{name}.txt").write_text("\n".join(ids) + "\n", encoding="utf-8", newline="\n")
    keep = set(ids)
    answers_path.with_name(answers_path.name.replace(".answers", f".{name}.answers")).write_text(
        "\n".join(json.dumps(a) for a in answers if a["case_id"] in keep) + "\n", encoding="utf-8", newline="\n")
print(f"{answers_path.name}: dev {len(dev)}, eval {len(eval_)}; dev 조합 {sorted(dev_keys)}")
