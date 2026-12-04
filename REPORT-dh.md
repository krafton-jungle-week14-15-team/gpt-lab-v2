# REPORT — mini GPT LLM 구현

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성합니다.

## 0. 반·팀원

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
|---|---|---|---|
| | | | |

---

## 1. 전체 흐름

text -> token -> Dataset -> attention -> GPT -> loss·classification이 어떻게 연결되는지 설명합니다.
대표 tensor 상태는 `python tools/selfcheck.py --day 7 --trace`로 확인할 수 있습니다.

```text
text
-> UTF-8 bytes / BPE token IDs
-> next-token Dataset (input, target)        (B, T) / (B, T)
-> tok_emb + pos_emb                         (B, T, C)
-> causal multi-head self-attention          (B, H, T, T) -> (B, T, C)
-> TransformerBlock x N                      (B, T, C)
-> final_norm -> out_head                    (B, T, V)
-> cross entropy loss / 다음 token 생성
-> out_head 교체 -> 마지막 non-pad 위치 logits (B, 2)
```

설명: 먼저 특수 토큰(0~3)과 byte 토큰 256개(4~259)를 사전에 등록하고, 훈련 텍스트에서 자주 이웃한 토큰 쌍을 반복해서 합쳐 260번부터 merge 토큰을 추가합니다. 완성된 사전(merges)은 텍스트를 토큰 ID로 바꾸는 encode와, 다시 텍스트로 되돌리는 decode에 사용됩니다.

Dataset은 토큰 ID 시퀀스를 슬라이딩 윈도우로 잘라 만든 input–target 쌍입니다. target은 input을 한 칸 민 것으로, 각 위치의 다음 토큰이 정답이 됩니다. 모델의 예측과 target을 비교해 손실(오차)을 계산합니다.

input의 각 토큰 ID는 토큰 임베딩 표에서 다차원 벡터를 조회해 변환됩니다. 여기에 샘플 안에서의 절대 위치(0, 1, 2, …)에 해당하는 위치 임베딩 벡터를 더해 입력 임베딩을 만들고, 이것이 어텐션의 입력으로 전달됩니다. 두 임베딩 표의 값은 모두 학습으로 바뀝니다.

---

## 2. 핵심 구현

판단한 지점과 틀리기 쉬운 부분을 씁니다.

### 2.1 BPE (`get_pair_counts`, `merge_pair`, `train`)
### 2.2 Dataset (`GPTDatasetV1`)·Embedding
### 2.3 Attention (single-head, causal multi-head)
### 2.4 Block·GPT (LayerNorm, FeedForward, TransformerBlock, GPTModel, `calc_loss_batch`, generation)
### 2.5 분류 (`prepare_for_classification`, `last_token_logits`)

---

## 3. 검증 결과

- 전체 테스트 결과 (`python tools/selfcheck.py --all`):
- 초기 loss와 `ln(vocab_size)` 비교: ____ vs ____
- causal mask 확인 (mask 적용 전·후 attention matrix, 미래 token 변경 실험):
- tiny-batch overfit: 초기 loss ____ -> 최종 loss ____ (____ step)

---

## 4. 규모별 실행

완료하지 못한 규모는 중단한 위치, 실행 환경, 확인한 결과를 기록합니다.

| 규모 | vocab | context | parameter 수 | step | 실행 범위 | train loss 변화 | validation loss 변화 |
|---|---:|---:|---:|---:|---|---|---|
| Smoke | 300 | 32 | | | | | |
| Light | 1000 | 64 | | | | | |
| Basic | 3000 | 128 | | | | | |

- 실행 환경 (로컬 CPU / Colab GPU 등):
- loss curve: (이미지 첨부)
- 완료한 가장 큰 규모의 생성 예시 (prompt, 생성 방식, 결과):
- 감성 분류 실행 조건 (backbone, 데이터 수, max_length, epoch):
- 감성 분류 loss, 관찰 정확도, 예측 예시:

---

## 5. 오류와 해결

| 증상 (오류 메시지) | 최소 입력 | 실제 tensor 상태·실패한 불변조건 | 원인 | 수정 후 검증 |
|---|---|---|---|---|
| | | | | |

---

## 6. 참고와 AI 사용

AI 사용 자체는 감점 사유가 아닙니다. 사용 사실과 검증 과정을 기록합니다.

| 출처 (교재 / HINTS.md 단계 / 동료 / AI) | 질문·참고 내용 | 먼저 시도한 것 | 직접 검증한 방법 |
|---|---|---|---|
| | | | |

---

## 7. 회고

- 이해한 개념:
- 남은 질문:
- 다시 구현할 때 확인할 것:

## 8. 이해 못 한 내용

Day1
GPT는 입력 값을 임베딩 -> 트랜스포머(어텐션, MLP) * 12 -> 출력층을 거쳐 다음에 올 토큰을 결정한다.
임베딩은 토큰의 벡터를 가지고 있는 행렬, 트랜스포머는 가중치를 가지고 있는 행렬이라면,
어텐션과 MLP이 각각이 가지고 있는 가중치의 차이점은 뭘까? 트랜스 포머를 지나면 문맥이 섞인 벡터?

BERT는 인코더만 사용해서 문맥 벡터를 출력한다고 함. 뒤에 층을 두어 스팸/스팸 아님을 분류. 출력이 작아 파라미터가 개수가 적음. 자가 회귀를 안 해서 빠름

어텐션에서 Head, K, Q, V의 의미

Day2
`id_to_token`, `token_to_id`, `merges`의 의미와 쓰임새

id_to_token: ID → 바이트
- decode

token_to_id: 바이트 → ID
- 특수 토큰 ID 찾기
- 사전 확인
- 사전 복원

merges: 합친 pair를 순서대로 기록
- encode에서 merges 순서대로 merge_pair 실행

> id, token 쌍 빠르게 찾기 위해 양방향 사전 사용

Day5
어텐션의 의미는 주변 토큰들의 특징(V)을 영향도(어텐션 가중치)만큼 섞어서 문맥이 반영된 새 특징(문맥 벡터)를 만드는 과정이다.
멀티 헤드 어텐션 방식에서 최종 문맥 벡터는, 각 멀티 헤드 어텐션이 완성한 문맥 벡터들을 이어붙이는 방식(concat)을 사용한다고 한다.
이어 붙이는 방식을 하면 순서가 유지되고, 이 순서가 출력 값을 뽑을 때 사용된다고 하는데,
이어 붙여진 문맥 벡터의 의미와 이것이 어떻게 활용되는지 궁금하다.

## 9. 관찰 일지

Transformer Explainer(GPT2)

- Sampling: 확률대로 주사위를 굴려서 고르는 방식
  - Tok-k: 상위 k개만 후보로 사용
  - Top-p: 누적 확률 p%까지만 후보로 사용
- Temperature: 선택이 고르게 퍼지는 정도. 0.2 ~ 1.5, 높을 수록 엉뚱한 답 고름

주어진 입력: I have

temp: 0.8, top-k: 1
I have a lot of respect for the people who are here.
: 재실행시 바뀌지 않음
: 1순위만 고름

temp: 0.8, top-k: 3
I have a few questions about the new rules.
: 대부분 1순위를 고름. 2순위도 고름
: 재실행시 자주 바뀜

temp: 4, top-k: 3
I have to say, this was an interesting and fun project
: 3순위를 자주 고름
: 재실행시 항상 바뀜

> 같은 입력 시, 다른 결과 문장을 나오게 하기 위해선 top-k가 2 이상이여야 함.
> 자가 회귀 중 한 번이라도 다른 토큰을 선택하면 그 이후의 문장이 크게 달라짐.

