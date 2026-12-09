# REPORT — mini GPT LLM 구현

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성합니다.

## 0. 반·팀원

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
|---|---|---|---|
| 4 | AI 못된고양이 | 이현지A, 오동환 | 교재, AI 답변 참고 |

---

## 1. 전체 흐름

text -> token -> Dataset -> attention -> GPT -> loss·classification이 어떻게 연결되는지 설명합니다.
대표 tensor 상태는 `python tools/selfcheck.py --day 7 --trace`로 확인할 수 있습니다.

```text
text
-> UTF-8 bytes / BPE token IDs
-> next-token Dataset (input, target)        (B, T) / (B, T)
-> tok_emb + pos_emb                         (B, T, D)
-> causal multi-head self-attention          (B, H, T, T) -> (B, T, D)
-> TransformerBlock x N                      (B, T, D)
-> final_norm -> out_head                    (B, T, V)
-> cross entropy loss / 다음 token 생성
-> out_head 교체 -> 마지막 non-pad 위치 logits (B, 2)
```

설명: 먼저 특수 토큰(0\~3)과 byte 토큰 256개(4\~259)를 사전에 등록하고, 훈련 텍스트에서 자주 이웃한 토큰 쌍을 반복해서 합쳐 260번부터 merge 토큰을 추가합니다. 완성된 사전(merges)은 텍스트를 토큰 ID로 바꾸는 encode와, 다시 텍스트로 되돌리는 decode에 사용됩니다.

Dataset은 토큰 ID 시퀀스를 슬라이딩 윈도우로 잘라 만든 input–target 쌍입니다. target은 input을 한 칸 민 것으로, 각 위치의 다음 토큰이 정답이 됩니다. 모델의 예측과 target을 비교해 손실(오차)을 계산합니다.

input의 각 토큰 ID는 토큰 임베딩 표에서 다차원 벡터를 조회해 변환됩니다. 여기에 샘플 안에서의 절대 위치(0, 1, 2, …)에 해당하는 위치 임베딩 벡터를 더해 입력 임베딩을 만들고, 이것이 어텐션의 입력으로 전달됩니다. 두 임베딩 표의 값은 모두 학습으로 바뀝니다.

어텐션은 입력 임베딩 X(B, T, D)에 가중치 W_q, W_k, W_v(D, D)를 곱해 Q, K, V(B, T, D)를 만들고, 이것으로 문맥 벡터(B, T, D)를 계산합니다.

1. 어텐션 점수: Q와 K의 전치를 내적해, 각 토큰(Query)이 다른 모든 토큰(Key)과
   얼마나 비슷한지 계산합니다. → (B, T, T)
2. 스케일링: 값이 너무 커지지 않도록 √d_k로 나눕니다.
3. causal mask: 미래 토큰 자리를 -inf로 채워 볼 수 없게 합니다.
4. softmax: 각 행의 합이 1이 되도록 정규화해 어텐션 가중치를 얻습니다. → (B, T, T)
   이 가중치가 현재 토큰이 각 토큰에게서 영향을 받는 정도입니다.
5. 가중합: 어텐션 가중치에 V를 곱해 문맥 벡터를 얻습니다. → (B, T, D)
   문맥 벡터는 다른 토큰들의 정보를 영향받는 정도만큼 섞은 새 표현입니다.

> X(B,T,D) → Q,K,V(B,T,D) → QKᵀ/√d_k (B,T,T) → mask → softmax (B,T,T) → @V → 문맥 벡터(B,T,D)

멀티헤드 어텐션은 어텐션을 h개의 헤드로 나누어 병렬로 계산합니다.
각 헤드는 자기만의 W_q, W_k, W_v를 가지므로 서로 다른 어텐션 가중치를 학습합니다.
그래서 헤드마다 토큰 사이의 다른 관계(예: 문법적 관계, 의미적 관계)에 집중할 수 있습니다.
각 헤드의 문맥 벡터를 이어 붙인(concat) 뒤 출력 가중치 W_o로 섞으면, 여러 관점의 정보가 담긴 하나의 문맥 벡터가 만들어집니다.

X (B, T, D)
→ Q, K, V (B, T, D)
→ 헤드로 분리: (B, h, T, head_dim)        ※ head_dim = D / h
→ 헤드별 어텐션: 가중치 (B, h, T, T) → 문맥 벡터 (B, h, T, head_dim)
→ 헤드 합치기(concat): (B, T, D)
→ W_o (D, D) 적용: 최종 출력 (B, T, D)

어텐션에서 만들어진 문맥 벡터는 입력에 더해지고(잔차 연결), LayerNorm을 거친 뒤 피드 포워드 블록으로 들어갑니다.
피드 포워드 블록은 선형층(C → 4C), GELU 활성화 함수, 선형층(4C → C) 순서로 구성됩니다.
어텐션이 토큰 사이의 정보를 섞는다면, 피드 포워드는 토큰마다 따로 그 벡터를 비선형적으로 변환해 표현을 더 풍부하게 만듭니다.
피드 포워드의 출력도 다시 입력에 더해지며(잔차 연결), 이 파라미터들은 다음 토큰 예측 loss를 줄이는 방향으로 다른 층과 함께 학습됩니다.

LayerNorm은 각 토큰의 벡터(C 차원)를 평균 0, 분산 1로 정규화한 뒤, 학습 가능한 scale(γ)과 shift(β)를 적용합니다.
이렇게 층마다 값의 분포를 일정하게 유지해, 값이 너무 커지거나 작아지는 것을 막고 학습을 안정시킵니다.

숏컷(잔차) 연결은 어텐션이나 피드 포워드의 출력을 원래 입력에 더하는 구조입니다(x + F(x)).
덕분에 블록을 여러 번 거쳐도 원래 정보가 유지되고, 각 블록은 입력에 더할 변화량만 학습하면 됩니다.
역전파 때는 덧셈 경로를 통해 기울기가 그대로 앞쪽 층까지 전달되므로, 층이 깊어져도 기울기 소실이 줄어듭니다.

트랜스포머 블록은 두 부분으로 구성됩니다.
① LayerNorm → Multi-Head Attention → Dropout → 숏컷(입력에 더하기)
② LayerNorm → FeedForward → Dropout → 숏컷(입력에 더하기)
입력과 출력의 shape이 (B, T, C)로 같기 때문에 블록을 여러 번 쌓을 수 있습니다.
GPT-2 small(124M) 기준으로 12개를 쌓고, 마지막 블록 뒤에 final LayerNorm과 out_head를 거쳐 logits (B, T, V)를 출력합니다.

final LayerNorm은 마지막 트랜스포머 블록의 출력(B, T, C)을 정규화해 값의 분포를 안정시킵니다.
out_head는 선형층(C → V)으로, 단어마다 하나씩 있는 C차원 가중치 벡터와 각 토큰의 은닉 벡터를 내적해 어휘 전체에 대한 점수(logits, B, T, V)를 계산합니다. (GPT-2 원본은 이 가중치를 토큰 임베딩 행렬과 공유합니다: weight tying)
logits에 softmax를 적용하면 다음 토큰이 각 단어일 확률이 됩니다.

학습 시에는 logits(B, T, V)와 target(B, T)을 cross_entropy에 넣어 loss를 구합니다.
이 함수는 내부에서 log_softmax로 로그 확률을 계산하고, 정답 토큰의 로그 확률에 -를 붙인 값을 모든 위치(B×T)에 대해 평균 냅니다.
이 loss를 역전파해 각 파라미터의 기울기를 계산하고, 옵티마이저(AdamW 등 경사 하강법 계열)가 그 기울기 방향으로 파라미터를 업데이트합니다.

추론 시에는 logits의 마지막 위치(B, V)만 꺼내 다음 토큰을 고릅니다.
가장 확률이 높은 토큰을 고르면 greedy decoding입니다.
다양성을 높이려면 top-k로 상위 k개 토큰만 남기고, logits를 temperature로 나눈 뒤 softmax한 확률에서 토큰을 샘플링합니다.
고른 토큰을 입력 뒤에 이어 붙여 다시 모델에 넣는 과정을 반복하고, 마지막에 토큰 ID들을 decode해 텍스트로 변환합니다.

---

## 2. 핵심 구현

판단한 지점과 틀리기 쉬운 부분을 씁니다.

### 2.1 BPE (`get_pair_counts`, `merge_pair`, `train`)
- `merge_pair`: 합치지 않는 토큰도 결과에 넣어야 한다. 빠뜨리면 에러 없이 토큰이 사라진다.
- 기본 토큰은 입력 텍스트의 문자가 아니라 처음부터 등록된 byte 256개다. 한글 한 글자는 3바이트다.

### 2.2 Dataset (`GPTDatasetV1`)·Embedding
- input에는 토큰 ID(정수)만 있다. 벡터는 임베딩 표에서 ID로 꺼낸다.

### 2.3 Attention (single-head, causal multi-head)
- 점수 shape는 (B, T, T)이고, 순서는 softmax → @V다.
- causal mask는 미래 토큰을 가리는 장치다. 과적합 방지는 dropout의 역할이다.

### 2.4 Block·GPT (LayerNorm, FeedForward, TransformerBlock, GPTModel, `calc_loss_batch`, generation)
- GPT-2(Pre-LN)는 LayerNorm을 어텐션·FFN의 입력에 건다.
- out_head는 logits를 내고, 확률은 softmax를 거쳐야 나온다. temperature는 argmax가 아니라 샘플링과 함께 써야 효과가 있다.

### 2.5 분류 (`prepare_for_classification`, `last_token_logits`)
- emb_dim은 교체 전에 `model.out_head.in_features`로 읽는다. 고정값을 쓰면 규모가 바뀔 때 크기가 맞지 않는다.
- 동결 → head 교체 → 마지막 블록·final_norm 풀기 순서를 지키고 `model`을 반환한다.

---

## 3. 검증 결과

- 전체 테스트: 97 passed, 0 failed (Day 2~8)
- 초기 loss vs `ln(vocab_size)`: 5.816 vs 5.704 (Smoke, vocab 300)
- causal mask: `causal_mask=True`이면 attention matrix의 상삼각이 모두 0이다. 미래 token(위치 5~7)을 바꿔도 과거(0~4) 출력이 같다 (True).
- tiny-batch overfit: 5.850 → 0.0030 (200 step). 기준(초기의 30% 이하) 통과

---

## 4. 규모별 실행

| 규모 | vocab | context | parameter 수 | step | 실행 범위 | train loss 변화 | validation loss 변화 |
|---|---:|---:|---:|---:|---|---|---|
| Smoke | 300 | 32 | 140,160 | 67 | 완료 (1 epoch) | 5.750 → 4.556 | 5.802 → 4.434 |
| Light | 1000 | 64 | 660,224 | 800 | 완료 (5 epoch) | 7.094 → 5.458 | 7.063 → 5.633 |
| Basic | 3000 | 128 | 2,954,112 | 784 | 완료 (2 epoch) | 8.161 → 6.741 | 8.162 → 6.806 |

- 실행 환경: 로컬 Mac (Apple Silicon, MPS)
- loss curve: ![alt text](image.png)
- 생성 예시 (Basic 2 epoch, "이 영화는", greedy): `이 영화는 영화! 아야.. 이러지. 정말.. 정말 잘 보고...너무너무너무…`
- 감성 분류 조건: Light backbone, train 4,000 / val 800, max_length 64, 3 epoch
- 감성 분류 결과: val loss 0.812 → 0.690, 관찰 정확도 train 77.5% / val 59.7% (Smoke backbone은 49.7%)
  - 예측 예시: "블랙 코미디가 싫어요." → 부정 ✓, "개재미없다. 감독의 연출력의 한계" → 긍정 ✗
  - train과 val의 차이가 커서 과적합 경향이 있다. pad 개수가 달라도 결과가 같다 (True).

---

## 5. 오류와 해결

| 증상 (오류 메시지) | 최소 입력 | 실제 tensor 상태·실패한 불변조건 | 원인 | 수정 후 검증 |
|---|---|---|---|---|
| `merge_pair` 결과에서 토큰이 사라짐 (에러 없음) | `merge_pair([5,5,5], (5,5), 99)` | 기대 `[99, 5]` → 실제 `[99]` | else에서 원래 토큰을 넣지 않음. while 조건 때문에 마지막 토큰을 처리하지 못함 | `while i < len(ids)`로 바꾸고 범위 확인을 if 안으로 옮김. Day 2 17 passed |
| `AttributeError: 'dict' object has no attribute 'append'` | `BPETokenizer(300).train('aaabdaaabac')` | `id_to_token`이 dict | 리스트로 착각해 `append`를 씀 | `id_to_token[new_id] = ...`. merges가 손 계산과 일치 |
| causal mask가 적용되지 않음 (에러 없음) | `x` (1, 5, 4) | weight 상삼각이 0이 아님 | `masked_fill`의 반환값을 저장하지 않음 | `scores = scores.masked_fill(...)`. 상삼각 0, 과거 출력 동일 True |
| 분류 head 입력 크기 불일치 | Smoke backbone (emb 64) | head 입력 크기가 64와 맞지 않음 | emb_dim을 `BASE_CONFIG`로 하드코딩함 | `out_head.in_features`로 읽음. Day 8 11 passed |

---

## 6. 참고와 AI 사용

| 출처 (교재 / HINTS.md 단계 / 동료 / AI) | 질문·참고 내용 | 먼저 시도한 것 | 직접 검증한 방법 |
|---|---|---|---|
| 교재 2장, AI | BPE merge 규칙, `train` 루프 | `"aaabdaaabac"`를 손으로 계산하고 직접 구현 | 손 계산과 merges 비교, Day 2 테스트 |
| 교재 3장, AI | 작성한 attention 코드 리뷰 | `scaled_dot_product_attention` 직접 작성 | mask 버그 수정, 미래 token 변경 실험 |
| 교재 6장, AI | `prepare_for_classification` 리뷰, non-pad 위치 | 동결과 head 교체 직접 작성 | AI 코드를 이해한 뒤 직접 작성, pad 길이 실험, Day 8 테스트 |
| AI | 개념 정리 문장 검토 | 정리 문장을 먼저 작성 | 틀린 부분을 교재와 대조해 수정 |

---

## 7. 회고

- 이해한 개념: 각 파라미터가 학습하는 것
  - 임베딩: 비슷한 문맥의 토큰 벡터가 가까워진다.
  - W_Q / W_K / W_V: Q는 찾는 것, K는 가진 정보, V는 전달할 내용이다. Q·K로 가중치를 정하고 V를 가중합한다.
  - out_head: 문맥 벡터를 어휘 전체에 대한 다음 토큰 점수로 바꾼다.
- 남은 질문: LayerNorm의 scale·shift가 뜻하는 것, 블록 안에 LayerNorm이 있는데 final LayerNorm이 또 필요한 이유
- 다시 구현할 때 확인할 것: 멀티헤드 형상 변환 (B, T, D) → (B, H, T, d) → (B, H, T, T) → (B, H, T, d) → (B, T, D). transpose 뒤 view 전에 `.contiguous()`, √ 안에는 head_dim