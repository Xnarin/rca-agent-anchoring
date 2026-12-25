# 도구가 틀려도 버티는 장애 원인 분석 AI Agent

장애 원인을 찾는 LLM Agent는 통계 도구가 준 순위에 끌려갑니다. 순위에서 정답이 빠지면 정답률이 93%에서 28%로 떨어집니다. 모델은 그대로 두고 도구, 지시문, 추론 강도를 바꿔 **같은 상황의 정답률을 94%로** 높였습니다.

![다섯 방식의 정답률. 최종 방식은 순위에서 정답이 빠졌을 때 94%, 순위가 정상일 때 97%](docs/images/result.png)

공개 벤치마크 [RCAEval](https://github.com/phamquiluan/RCAEval)에서 개발에 쓰지 않은 477문제를 세 번씩 푼 평균입니다(계산만 한 방식은 한 번). 모델은 Claude Haiku 5.5입니다.

## 문제: 틀린 순위는 순위가 없는 것보다 나빴다

![순위 상태에 따른 기존 Agent의 정답률](docs/images/problem.png)

기존 Agent의 지시문에는 "순위 하나만 믿지 말고 의심 서비스를 직접 확인하라"가 이미 있습니다. 그래도 순위에 없는 서비스는 거의 열어 보지 않았습니다. 오답의 93%는 정답 서비스를 한 번도 조회하지 않은 경우였습니다.

순위 도구를 아예 없애면 87%를 맞혔습니다. 정보가 더 적은데도 더 잘했으니, 정보가 부족해서가 아니라 틀린 순위에 끌려간 것입니다.

## 해결: 답을 내기 전에 전체 현황을 확인하게 했다

![기존 방식과 최종 방식의 실행 순서, 그리고 실제 예](docs/images/structure.png)

1. **도구 추가:** `service_overview`는 모든 서비스의 장애 전후 평균을 이름순으로 보여 줍니다. 점수와 순위는 넣지 않았습니다.
2. **순서 지시:** "제출하기 전에 이 도구를 부르라"를 지시문에 넣었습니다. "이런 도구가 있다"고 소개만 했을 때는 부르지 않는 문제가 많았습니다.
3. **추론 강도:** effort를 낮음에서 높음으로 올렸습니다. 1번과 2번은 정답을 보게 하고, 3번은 본 것 중에서 고르는 일을 돕습니다.

시도했지만 쓰지 않은 방법도 있습니다.

| 방법 | 결과 |
|---|---|
| "순위에 원인이 빠졌을 수 있다"고 알려 주기 | 순위 밖을 3곳 이상 확인하라고 구체적으로 시키니 크게 올랐지만, 합격 기준에는 못 미침 |
| 답을 한 번 돌려보내 "원인인지 결과인지" 되묻기 | 고친 문제 3개, 망친 문제 3개라 버림 |
| 순위를 본 답과 못 본 답을 합치기 | 정답이 빠졌을 때 순위 도구를 뺀 것보다 낮고, 비용은 약 두 배 |

## 어떻게 검증했나

- 735문제를 **고치기 82, 고르기 176, 시험 477**로 나눴습니다. 풀이 기록은 고치기용만 읽었고, 시험용은 코드를 고정한 뒤 한 번만 썼습니다.
- 정답만 빼면 빠진 이름을 찍어도 맞힐 수 있어서, 무고한 서비스 2개도 함께 뺐습니다.
- 비슷한 문제를 따로 세지 않으려고 (시스템, 서비스, 장애) 조합 단위로 순열 검정과 부트스트랩을 했습니다.
- 비교 여섯 가지와 순서를 시험 전에 정했습니다. 모두 통과했습니다.

| 순서 | 최종 방식이 이것을 만족하는가 | 순위 상태 | 차이 [95% 구간] |
|---|---|---|---|
| 1 | 기존 Agent보다 높다 | 정답 빠짐 | +66.2%p [60.1, 72.2] |
| 2 | 기존 Agent보다 나쁘지 않다 (허용 5%p) | 정상 | +2.9%p [0.8, 5.3] |
| 3 | 순위 도구 제거에 뒤지지 않는다 (허용 5%p) | 정답 빠짐 | +5.7%p [1.2, 10.4] |
| 4 | 순위 도구 제거보다 높다 | 정상 | +9.0%p [4.8, 13.6] |
| 5 | 추론 강도만 높인 것보다 높다 | 정답 빠짐 | +20.3%p [15.2, 25.6] |
| 6 | LLM 없는 규칙보다 높다 | 정답 빠짐 | +25.2%p [19.1, 31.2] |

차이는 문제마다 세 번 중 두 번 이상 맞혔는지로 계산해서, 그림의 평균끼리 뺀 값과 조금 다릅니다. 원본 출력은 [results/verdict.txt](results/verdict.txt)에 있습니다.

## 한계

- **일부러 만든 스트레스 테스트입니다.** 개발용 258문제에서 정답이 순위 20등 밖으로 저절로 빠진 경우는 2개였습니다.
- 시스템 3종은 개발용과 시험용이 같습니다. 처음 보는 시스템에서도 되는지는 확인하지 않았습니다.
- 문제당 비용이 기존의 1.6~2.2배입니다 (약 $0.004).
- 네트워크 손실 장애에는 약합니다. 정답이 빠졌을 때 75%로, 순위 도구를 뺀 것(79%)보다 낮습니다.
- 추론 강도만 높인 방식은 순위가 정상일 때 시험용으로 재지 않았습니다. 고르기용에서는 최종 방식과 같은 95%였습니다.
- LLM 없는 규칙을 더 다듬으면 77%까지 오릅니다 (`verdict.txt`의 A3).
- 첫 커밋은 실험이 끝난 뒤에 했습니다. 그래서 시험 전에 코드를 고정했다는 것을 git 기록만으로는 확인할 수 없습니다.

## 직접 해 보기

Python 3.13과 [uv](https://docs.astral.sh/uv/)를 씁니다. 두 저장소를 나란히 둡니다.

```bash
git clone --branch 1.12.3 https://github.com/phamquiluan/RCAEval
# 이 저장소를 context-rca 폴더로 받은 뒤
cd context-rca
uv venv --python 3.13
uv pip install -e "../RCAEval[agent]" pyarrow pytest
```

데이터는 RCAEval이 내려받습니다. `re2-ob` 하나만 있으면 테스트와 예시를 돌릴 수 있습니다 (푼 뒤 약 8GB).

```bash
uv run rcaeval-agent export --dataset re2-ob --out agent_tasks
uv run python scripts/split.py agent_tasks/re2-ob.answers.jsonl splits
uv run python -m pytest tests -q     # 가짜 LLM을 써서 API 키가 필요 없음. 다른 데이터셋이 필요한 2개는 건너뜀
```

그림에 나온 이메일 서비스 문제를 두 방식으로 풀어 봅니다. `.env`에 `ANTHROPIC_API_KEY`가 필요하고, 두 번 합쳐 1센트보다 적게 듭니다.

```bash
# 기존 방식
uv run python -m context_rca.run --arm before --model anthropic/claude-haiku-5-5 --reasoning-effort low --hide-truth --decoys 2 --cases examples/case.txt --out runs/before/re2-ob
# 최종 방식
uv run python -m context_rca.run --arm after --model anthropic/claude-haiku-5-5 --reasoning-effort high --overview 2 --hide-truth --decoys 2 --cases examples/case.txt --out runs/after/re2-ob
# 풀이 읽기
uv run python scripts/show_trace.py runs/before/re2-ob
uv run python scripts/show_trace.py runs/after/re2-ob
```

<details>
<summary>최종 시험 전체를 다시 돌리기 (약 $32, 4시간 30분)</summary>

데이터셋 9개가 모두 필요합니다. 가장 큰 `re2-tt`는 푼 뒤 약 22GB입니다.

```bash
for ds in re1-ob re1-ss re1-tt re2-ss re2-tt re3-ob re3-ss re3-tt; do
  uv run rcaeval-agent export --dataset $ds --out agent_tasks
  uv run python scripts/split_groups.py agent_tasks/$ds.answers.jsonl splits/$ds
done
grep -v RCAEval frozen.sha256 | sha256sum -c -                       # 고정한 코드인지 확인
uv run python scripts/week3.py eval                     # 계획과 예상 비용만 출력 (넉넉히 잡아 약 $44)
uv run python scripts/week3.py eval --go                # 실제로 실행
uv run python scripts/compare.py --root runs/w5 --split eval
```

`frozen.sha256`에는 RCAEval 파일 6개도 들어 있습니다. 줄바꿈이 CRLF인 Windows 사본의 값이라, 다른 환경에서는 버전(1.12.3)으로 확인합니다.

</details>

## 코드

| 경로 | 하는 일 |
|---|---|
| [context_rca/run.py](context_rca/run.py) | 실행기. 순위에서 정답과 미끼 빼기, 현황 도구와 지시문 추가, 호출마다 토큰과 비용 기록 |
| [scripts/week3.py](scripts/week3.py) | 단계별 실행 계획. `--go`를 붙여야 API를 씀 |
| [scripts/compare.py](scripts/compare.py) | 정답률, 정답이 사라진 단계, 검정, 합격 판정 |
| [scripts/ranking_errors.py](scripts/ranking_errors.py), [plan_checks.py](scripts/plan_checks.py) | 순위 도구가 틀리는 이유와 실험 설계 점검 (API 없음) |
| [scripts/split.py](scripts/split.py), [split_groups.py](scripts/split_groups.py), [split_design.py](scripts/split_design.py) | 문제 나누기 (시드 고정) |
| [splits/](splits) | 나눈 문제 번호. 정답은 들어 있지 않음 |
| [tests/](tests) | 정답이 Agent에게 보이지 않는지, 장치를 끄면 기존 Agent와 요청이 똑같은지 등을 확인 |

- **직접 만든 것:** 실험 설계, 위 표의 코드, 현황 도구와 지시문. 코드 작성에는 Claude Code를 사용했습니다.
- **가져다 쓴 것:** Agent의 반복 구조와 기본 도구 8종, 데이터, 채점기는 [RCAEval](https://github.com/phamquiluan/RCAEval)(MIT)의 것입니다. 원본은 고치지 않고 감싸서 썼습니다.

## 더 자세한 기록

- [1·2주차 실험 기록](docs/실험기록_1-2주차.md): 첫 가설을 버린 이유, 모델 다섯 설정 비교
- [3~5주차 실험 일지](docs/실험일지_3-5주차.md): 고친 과정, 실패한 방법, 최종 시험
