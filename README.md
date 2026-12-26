# 도구가 틀려도 버티는 장애 분석 AI Agent

[![tests](https://github.com/Xnarin/rca-agent-anchoring/actions/workflows/test.yml/badge.svg)](https://github.com/Xnarin/rca-agent-anchoring/actions/workflows/test.yml)

장애 원인을 찾는 AI Agent는 이상 탐지 도구가 준 순위에 끌려갑니다. 순위에서 정답이 빠지자 정답률이 93%에서 28%로 떨어졌습니다.
이미 쓰고 있어 뺄 수 없는 도구가 틀려도 버티도록, **모델은 그대로 두고 Agent가 일하는 방식을 바꿔 94%까지 끌어올렸습니다.**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/hero-dark.png">
  <img alt="같은 477문제를 푼 결과. 기존 Agent는 28%, 최종 방식은 94%를 맞혔다" src="docs/images/hero-light.png">
</picture>

<sub>한 칸이 한 문제입니다. 순위에서 정답이 빠진 상황에서 개발에 쓰지 않은 477문제를 세 번씩 풀고, 두 번 이상 맞힌 문제를 칠했습니다.</sub>

<table>
<tr><td nowrap><b>직접 정한 것</b></td><td>모델 대신 Agent의 구조를 고치는 방향, 90문제에서 735문제로 실험 확대, 고치기·고르기·시험용 문제 분리, 합격 기준과 버릴 방법의 최종 결정</td></tr>
<tr><td nowrap><b>새로 만든 것</b></td><td>순위를 조작하는 실험 장치, 전체 현황 도구와 지시문, 호출별 토큰·비용 기록, 통계 검정과 자동 판정</td></tr>
<tr><td nowrap><b>가져다 쓴 것</b></td><td><a href="https://github.com/phamquiluan/RCAEval">RCAEval</a>의 Agent 기본 구조와 도구 8종, 장애 데이터 735건(시스템 3종), 채점기</td></tr>
<tr><td nowrap><b>AI에게 맡긴 것</b></td><td>Claude Code로 코드와 문서 작성, 실험 실행, 분석과 개선안 초안</td></tr>
<tr><td nowrap><b>기술, 기간</b></td><td>Python, LiteLLM, Claude Haiku 5.5, pytest. 2026년 12월, 개인 프로젝트</td></tr>
</table>

## 문제: 틀린 순위는 없는 것보다 나빴습니다

여러 서비스 중 어디가 고장 났는지 찾을 때, Agent는 먼저 통계 도구가 준 "의심 순위"를 봅니다. 이 순위에서 정답을 일부러 빼 봤습니다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/problem-dark.png">
  <img alt="기존 Agent의 정답률. 정상 순위 93%, 순위 없음 87%, 정답이 빠진 순위 28%" src="docs/images/problem-light.png">
</picture>

순위를 아예 주지 않으면 87%를 맞힙니다. 정보가 더 적은 쪽이 더 잘했으니 정보 부족만으로는 설명되지 않습니다. **정답이 빠진 순위가 조사 범위를 좁힌 것**으로 봅니다. 순위가 없을 때는 풀이의 94%가 정답 서비스를 조회했지만, 정답이 빠진 순위를 받으면 33%만 조회했습니다. 조회한 서비스도 평균 7.6곳에서 5.4곳으로 줄었습니다. "순위 하나만 믿지 말라"는 지시가 이미 있었는데도 그랬습니다.

## 해결: 순위 말고도 전체를 보고 조사하게 했습니다

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/flow-dark.png">
  <img alt="기존은 순위 확인, 의심 서비스 조사, 답 제출. 최종은 순위 확인 다음에 전체 현황 확인이 추가됨" src="docs/images/flow-light.png">
</picture>

- **새 도구:** 모든 서비스의 장애 전후 값을 이름순으로 보여 줍니다. 또 끌려가지 않도록 점수와 순위는 뺐습니다.
- **구체적인 지시:** "답을 내기 전에 이 도구를 불러라"라고 정했습니다. 시험에서는 모든 풀이가 이 도구를 불렀고, 대부분(순위에서 정답이 빠졌을 때 98%) 조사를 시작할 때 불렀습니다.
- **추론 강도:** 더 깊이 생각하게 했습니다. 전체 현황을 받고도 정답 서비스를 더 조사하지 않아 틀린 문제가, 연습용 258문제에서 23개에서 4개로 줄었습니다.

<sub>가장 흔한 순서를 단순하게 그렸습니다. 절반은 전체 현황과 첫 지표 조회를 한 번에 함께 불렀고, 그 뒤에 조사를 이어 갔습니다.</sub>

이메일 서비스가 고장 난 실제 문제에서는 이렇게 달라졌습니다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/example-dark.png">
  <img alt="기존 방식은 순위에 없는 email을 놓치고 productcatalog를 답으로 냈고, 최종 방식은 email의 CPU가 0.28에서 18.3으로 뛴 것을 보고 맞혔다" src="docs/images/example-light.png">
</picture>

## 과정: 도구만 주면 끝이 아니었습니다

틀린 풀이를 읽고, 이유를 찾아 하나씩 고쳤습니다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/steps-dark.png">
  <img alt="기존 33%, 새 도구가 있다고 알려 줌 82%, 답을 내기 전에 꼭 부르게 함 91%, 추론 강도까지 높임 95%" src="docs/images/steps-light.png">
</picture>

<sub>고치는 데 쓴 82문제의 정답률입니다. 33%는 세 번 평균, 나머지는 한 번 푼 결과입니다. 최종 성능은 아래의 다른 477문제로 쟀습니다.</sub>

도구가 있다고 알려 주기만 했을 때는 82문제 중 15문제에서 부르지 않았습니다. 언제 부를지 정해 주자 1문제로 줄었습니다.

효과가 없어서 버린 방법도 있습니다. 답을 한 번 돌려보내 "다시 생각해 보라"고 했더니 164번 중 3번은 고치고 3번은 망쳤습니다.

## 결과: 순위가 틀려도 거의 흔들리지 않습니다

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/result-dark.png">
  <img alt="다섯 방식의 정답률. 기존 28%와 93%, 계산만 69%, 추론 강도만 높임 71%, 순위 도구 빼기 87%, 최종 방식 94%와 97%" src="docs/images/result-light.png">
</picture>

- **"더 깊이 생각하게만 하면?"** 순위에서 정답이 빠지면 71%에 그칩니다. 같은 추론 강도에서 새 도구와 지시를 더하자 94%가 됐습니다.
- **"LLM 없이 계산만 하면?"** 시험 전에 정한 규칙은 69%, 더 다듬은 규칙은 77%였습니다.
- **비용은** 문제당 약 $0.004입니다. 기존의 1.6\~2.2배지만 여전히 1센트가 안 됩니다.

### 일부러 망가뜨리지 않아도 도움이 되나?

순위를 건드리지 않고 푼 시험 결과를, 정답이 원래 순위의 어디에 있었는지로 나눠 봤습니다.

| 순위에서 정답의 위치 | 문제 수 | 기존 | 순위 도구 빼기 | 최종 방식 |
|---|---:|---:|---:|---:|
| 1\~3번째 줄 | 434 | 97% | 88% | 99% |
| 4번째 줄 이하 | 43 | 54% | 74% | 78% |

원래부터 순위가 많이 틀린 문제에서도 최종 방식이 기존 방식보다 많이 맞혔습니다. 다만 43문제뿐이고 시험이 끝난 뒤에 나눠 본 결과라 **참고용입니다.** 기존 방식과의 차이는 통계 기준을 넘지 못했고(p = 0.086), 순위 도구를 뺀 방식과는 우열을 가릴 수 없습니다.

### 그 도구를 빼면 되지 않나?

**뺄 수 있다면 빼는 편이 더 단순합니다.** 위 그림의 87%는 추론 강도가 낮을 때의 값입니다. 추론 강도를 맞춰 다시 재 보니 차이가 거의 없었습니다.

| 연습용 258문제 | 정답률 | 문제당 비용 |
|---|---:|---:|
| 순위 도구 빼기 + 높은 추론 강도 | 95% | $0.0057 |
| 순위 도구 빼기 + 높은 추론 강도 + 새 도구 | 95% | $0.0039 |
| 최종 방식, 순위가 정상일 때 | 96% | $0.0037 |
| 최종 방식, 순위에서 정답이 빠졌을 때 | 93% | $0.0043 |

그래서 이렇게 나눠 씁니다.

- **순위 도구를 뺄 수 있으면** 빼고 추론 강도를 높입니다. 이때 새 도구는 정답률을 올리지 않지만 비용을 약 3분의 1 줄입니다.
- **뺄 수 없으면** 최종 방식을 씁니다. 이미 쓰는 이상 탐지기의 결과가 Agent에게 들어가는 경우입니다. 새 도구는 이렇게 순위가 틀렸을 때 정답률을 크게 올립니다.

<sub>최종 시험이 끝난 뒤 추가한 비교입니다. 위의 두 줄은 세 번 평균, 아래 두 줄은 한 번 푼 결과이고, 시험용 477문제로는 확인하지 않았습니다.</sub>

### 숫자를 믿을 수 있게 한 방법

- 735문제를 **고치기 82, 고르기 176, 시험 477**로 나누고, 시험용은 코드를 고정한 뒤 한 번만 썼습니다.
- 빠진 이름을 찍어서 맞히기 어렵게, 무고한 서비스 2개도 순위에서 함께 뺐습니다. 그래도 지름길이 완전히 막히지는 않습니다. 순위에서 빠진 서비스 중 가장 크게 변한 곳을 고르면 LLM 없이도 85%를 맞힙니다. 다만 최종 방식에 이 지름길이 꼭 필요한 것은 아닙니다. 순위를 아예 주지 않아 빠진 이름을 알 수 없을 때도, 같은 도구와 지시로 95%를 맞혔습니다(위의 연습용 258문제).
- 시험 전에 정한 비교 여섯 가지가 모두 통계 기준을 통과했습니다. 자세한 수치는 [연구 보고서](docs/연구보고서.md)에 있습니다.

## 한계

- **일부러 도구를 망가뜨린 시험입니다.** 원래 순위에서 정답이 20위 밖으로 밀린 경우는 735문제 중 11개뿐이었습니다.
- **최종 방식은 Haiku 한 모델, 시스템 3종으로만 시험했습니다.** 다른 모델이나 처음 보는 시스템에서도 되는지는 모릅니다.
- **시험 문제 일부는 연습용과 비슷합니다.** 477문제 중 140개는 같은 서비스에 같은 장애가 난 사례가 연습용에도 있었습니다. 이를 빼도 30%에서 94%로 결론은 같습니다.
- **시험 전에 코드를 고정했다는 것을 git 기록으로 증명할 수는 없습니다.** 첫 커밋을 시험이 끝난 뒤에 올렸습니다.
- **네트워크 패킷 손실에 약합니다.** 순위에서 정답이 빠지면 75%로, 순위 도구를 뺀 것(79%)보다 낮습니다.

## 직접 해 보기

[uv](https://docs.astral.sh/uv/)만 있으면 됩니다. 테스트는 가짜 LLM과 가짜 데이터를 써서 API 키도, 데이터도 필요 없습니다.

```bash
git clone https://github.com/Xnarin/rca-agent-anchoring
cd rca-agent-anchoring
uv run pytest -q
```

<details>
<summary>위의 이메일 서비스 문제를 두 방식으로 풀어 보기 (API 키 필요, 1센트 미만)</summary>

`.env`에 `ANTHROPIC_API_KEY`를 넣고 실행합니다. 데이터는 RCAEval이 내려받으며 약 8GB가 듭니다.

```bash
uv run rcaeval-agent export --dataset re2-ob --out agent_tasks
uv run python scripts/split.py agent_tasks/re2-ob.answers.jsonl splits
# 기존 방식
uv run python -m context_rca.run --arm before --model anthropic/claude-haiku-5-5 --reasoning-effort low --hide-truth --decoys 2 --cases examples/case.txt --out runs/before/re2-ob
# 최종 방식
uv run python -m context_rca.run --arm after --model anthropic/claude-haiku-5-5 --reasoning-effort high --overview 2 --hide-truth --decoys 2 --cases examples/case.txt --out runs/after/re2-ob
# 풀이 읽기
uv run python scripts/show_trace.py runs/before/re2-ob
uv run python scripts/show_trace.py runs/after/re2-ob
```

</details>

<details>
<summary>최종 시험 전체를 다시 돌리기 (약 $32, 4시간 30분)</summary>

데이터셋 9개가 모두 필요합니다. 가장 큰 `re2-tt`는 푼 뒤 약 22GB입니다.

```bash
# 앞의 두 줄은 위의 예제에서 이미 했다면 건너뜁니다
uv run rcaeval-agent export --dataset re2-ob --out agent_tasks
uv run python scripts/split.py agent_tasks/re2-ob.answers.jsonl splits
for ds in re1-ob re1-ss re1-tt re2-ss re2-tt re3-ob re3-ss re3-tt; do
  uv run rcaeval-agent export --dataset $ds --out agent_tasks
  uv run python scripts/split_groups.py agent_tasks/$ds.answers.jsonl splits/$ds
done
git checkout eval-frozen                                # 시험 때의 코드
grep -v RCAEval frozen.sha256 | sha256sum -c -          # 고정한 코드인지 확인
uv run python scripts/week3.py eval                     # 계획과 예상 비용만 출력 (넉넉히 잡아 약 $44)
uv run python scripts/week3.py eval --go                # 실제로 실행
uv run python scripts/compare.py --root runs/w5 --split eval
```

시험 때의 코드는 `eval-frozen` 태그에 그대로 있습니다. 그 뒤에는 설치 파일과 자동 테스트를 더하고 결과에 영향이 없는 버그 두 개를 고쳤습니다. `frozen.sha256`에는 RCAEval 파일 6개도 들어 있습니다. 줄바꿈이 CRLF인 Windows 사본의 값이라, 다른 환경에서는 버전(1.12.3)으로 확인합니다.

</details>

## 코드

| 경로 | 하는 일 |
|---|---|
| [context_rca/run.py](context_rca/run.py) | 실행기. 순위 조작, 새 도구와 지시문, 토큰과 비용 기록 |
| [scripts/compare.py](scripts/compare.py) | 채점, 통계 검정, 합격 판정 |
| [scripts/week3.py](scripts/week3.py) | 단계별 실험 실행. `--go`를 붙여야 API를 씀. 이름의 week3은 계획할 때 붙인 번호 |
| [scripts/no_ranking.py](scripts/no_ranking.py) | 순위 도구를 뺀 추가 비교. 실행과 채점 |
| [scripts/eval_extra.py](scripts/eval_extra.py) | 시스템별, 장애별, 원래 순위별로 나눠 본 결과 |
| [scripts/behavior.py](scripts/behavior.py) | Agent가 무엇을 몇 번 조회했는지, 언제 새 도구를 불렀는지 집계 |
| [tests/](tests) | 정답이 Agent에게 새지 않는지 등을 확인. 올릴 때마다 자동으로 실행 |
| [splits/](splits), [results/](results) | 문제를 나눈 목록과 최종 결과 |

RCAEval의 코드는 고치지 않고 감싸서 썼습니다. 이 저장소와 RCAEval의 코드는 모두 [MIT 라이선스](LICENSE)입니다.

## 더 읽기

- [연구 보고서](docs/연구보고서.md): 관련 연구, 실험 설계, 통계, 장애 유형별 결과
- [1·2차 실험 기록](docs/실험기록_1-2차.md): 문제를 찾고 원인을 확인한 과정
- [실험 일지](docs/실험일지.md): 고친 과정과 최종 시험
