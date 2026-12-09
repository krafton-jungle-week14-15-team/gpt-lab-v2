# REPORT — mini GPT LLM 구현

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성합니다.

## 0. 반·팀원

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
|---|---|---|---|
| 4|AI 못된고양이 | 이현지A, 오동환 | 교제, AI 답변 참고 |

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

설명: 먼저 특수 토큰(0~3)과 byte 토큰 256개(4~259)를 사전에 등록하고, 훈련 텍스트에서 자주 이웃한 토큰 쌍을 반복해서 합쳐 260번부터 merge 토큰을 추가합니다. 완성된 사전(merges)은 텍스트를 토큰 ID로 바꾸는 encode와, 다시 텍스트로 되돌리는 decode에 사용됩니다.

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
- `merge_pair`에서 pair가 아닌 토큰을 결과에 넣지 않아 토큰이 사라졌다. 합치지 않는 토큰도 `out.append(ids[i])`로 넣어야 한다.
- `id_to_token`을 리스트로 착각하고 `append`를 써서 `AttributeError`가 났다. dict이므로 `id_to_token[new_id] = ...`로 넣어야 한다.
- 기본 토큰을 "입력 텍스트의 문자"라고 생각했다. 실제로는 텍스트와 상관없이 처음부터 등록되는 **byte 256개**이고, 한글 한 글자는 3바이트다.

### 2.2 Dataset (`GPTDatasetV1`)·Embedding
- input에 벡터가 들어 있다고 생각했다. input에는 **토큰 ID(정수)**만 있고, 벡터는 임베딩 표에서 ID로 꺼낸다.

### 2.3 Attention (single-head, causal multi-head)
- 어텐션 점수 shape를 (B, T, D)로 썼다. 토큰 대 토큰 점수라서 **(B, T, T)**이다. V도 (D, D)가 아니라 (B, T, D)이다.
- V를 곱한 뒤 softmax를 한다고 썼다. 순서가 반대로 **softmax → @V**이다.
- 문맥 벡터가 "영향의 정도"라고 썼다. 영향의 정도는 **어텐션 가중치**이고, 문맥 벡터는 그 가중치로 V를 가중합한 결과다.
- causal mask가 과적합을 막는다고 생각했다. mask는 **미래 토큰을 못 보게** 하는 장치다. 과적합 방지는 dropout의 역할이다.

### 2.4 Block·GPT (LayerNorm, FeedForward, TransformerBlock, GPTModel, `calc_loss_batch`, generation)
- LayerNorm을 어텐션·FFN의 출력에 건다고 생각했다. GPT-2(Pre-LN)는 **입력**에 건다.
- final LayerNorm이 점수를 계산하고 out_head가 확률을 낸다고 생각했다. final LayerNorm은 정규화만 하고, out_head는 **logits**를 내며, 확률은 **softmax**를 거쳐야 나온다.
- 학습 전 loss가 최댓값이라고 생각했다. ln(V)는 "아무것도 모르는 상태"의 기준선이다. 틀린 답을 확신하면 loss가 더 커진다.
- temperature를 argmax와 함께 썼다. argmax는 temperature를 바꿔도 결과가 같다. **샘플링**을 해야 다양성이 생긴다.

### 2.5 분류 (`prepare_for_classification`, `last_token_logits`)
- emb_dim을 `BASE_CONFIG["emb_dim"]`으로 고정했다. 그러면 규모가 다른 모델(Smoke, Light)에서 크기가 맞지 않는다. 교체하기 전에 `model.out_head.in_features`로 읽어야 한다.
- 마지막 블록과 final_norm을 다시 풀어 주는 단계와 `return model`을 빠뜨렸다. 그러면 새 헤드만 학습되거나 함수가 `None`을 반환한다.
---

## 3. 검증 결과

-- 전체 테스트 결과: 97 passed, 0 failed
  - Day 2 BPE 17 / Day 3 Dataset 6 / Day 4 Single-head 10 / Day 5 Multi-head 12 / Day 6 Block 13 / Day 7 GPTModel·loss 28 / Day 8 분류 11
- 초기 loss와 `ln(vocab_size)` 비교: 5.816 vs 5.704 (Smoke, vocab 300, logits (4, 16, 300))
- causal mask 확인 (mask 적용 전·후 attention matrix, 미래 token 변경 실험):
  - attention matrix (MultiHeadAttention, T=5, head 0): `causal_mask=True`이면 대각선 위쪽이 모두 0.000이고, 첫 행은 [1.0, 0, 0, 0, 0]이다. `causal_mask=False`이면 모든 칸에 0.13~0.28 사이 값이 퍼져 미래 위치도 본다. 마지막 행은 두 경우가 똑같다.
  - 미래 token 변경: 위치 5~7을 바꿔도 과거(0~4) 출력이 동일하다 → True
  - (Day 4 single-head에서도 위치 3~4를 바꿨을 때 0~2 출력 동일 → True)
- tiny-batch overfit: 초기 loss 5.850 -> 최종 loss 0.0030 (200 step, batch 2×8, lr 3e-3)
  - step 50: 0.0132, step 100: 0.0063, step 150: 0.0041 → 초기의 0.05%로, 기준(30% 이하)을 크게 통과
---

## 4. 규모별 실행

완료하지 못한 규모는 중단한 위치, 실행 환경, 확인한 결과를 기록합니다.

| 규모 | vocab | context | parameter 수 | step | 실행 범위 | train loss 변화 | validation loss 변화 |
|---|---:|---:|---:|---:|---|---|---|
| Smoke | 300 | 32 | 140,160 | 67 | 완료 (1 epoch, BPE 직접 학습 5천 자, train 270 / val 55 sample) | 5.750 → 4.556 | 5.802 → 4.434 |
| Light | 1000 | 64 | 660,224 | 800 | 완료 (5 epoch, 제공 vocab, 10만 자, train 1,282 / val 128 sample) | 7.094 → 5.458 | 7.063 → 5.633 |
| Basic | 3000 | 128 | 2,954,112 | 784 | 완료 (2 epoch, BPE 직접 학습 501초 + encode 238초, train 6,281 / val 557 sample) | 8.161 → 6.741 | 8.162 → 6.806 |

- 실행 환경: 로컬 Mac (Apple Silicon, MPS), Python 3.12, torch 2.15.0
  - 추가 실험 (`compare_loss.py --epochs 10`, 세 규모 모두 10 epoch):
    Smoke train 2.071 / val 3.507 (6초), Light 4.492 / 5.004 (12초), Basic 5.015 / 5.489 (107초)
  - Smoke는 10 epoch에서 train만 내려가고 val은 약 3.4에서 멈춰 과적합. Light·Basic은 10 epoch까지 val이 계속 내려감.
- loss curve: ![alt text](image.png)
- 완료한 가장 큰 규모의 생성 예시:
  - Basic 2 epoch, prompt "이 영화는", greedy, 40 token
    → `이 영화는 영화! 아야.. 이러지. 정말.. 정말 잘 보고...너무너무너무너무…`
  - (참고) Basic 10 epoch, 같은 조건
    → `이 영화는 처음부터 끝까지 봤다. 그걸로 봤다. 정말 잘생겼다. 그때마다 말고...이에 가치를 보인다. 그려운 영화다.`
- 감성 분류 실행 조건:
  - backbone: Light 사전 학습 checkpoint (`light_ckpt.pth`, 5 epoch)
  - 데이터 수: train 4,000 / val 800 (NSMC 감성)
  - max_length: 64 (Light context_length)
  - epoch: 3, batch 16, AdamW lr 5e-4, weight_decay 0.1
  - 학습 parameter: 198,402 / 전체 532,482 (마지막 블록 + final_norm + 분류 head)
- 감성 분류 loss, 관찰 정확도, 예측 예시:
  - loss: train 0.865 → 0.549, val 0.812 → 0.690 (중간 최저 0.678)
  - 관찰 정확도: train 50.00% → 65.00% → 77.50%, val 56.56% → 56.88% → 59.69%
  - 예측 예시 (val 앞 5개 중 3개 정답):

    | 정답 | 예측 | 리뷰 |
    |---|---|---|
    | 부정 | 긍정 ✗ | 개재미없다. 감독의 연출력의 한계 |
    | 긍정 | 긍정 ✓ | 이제서야 보게된 대 명작 연출미가 정말 훌륭하다!!!!!!!! |
    | 부정 | 긍정 ✗ | 소주미라클을 만들어라 |
    | 긍정 | 긍정 ✓ | 귀여운 캐릭터들도 많이 나와서 보러 가야 겠어요.. |
    | 부정 | 부정 ✓ | 블랙 코미디가 싫어요. |

  - 비교: Smoke backbone (train 2,000 / val 500, 2 epoch)은 val 49.69%로 찍기 수준. Light backbone으로 바꾸자 59.69%로 올라감.
  - 관찰: train 정확도는 77.5%까지 오르지만 val은 60% 근처에 머묾 → 작은 backbone과 적은 데이터 때문에 과적합 경향.
  - padding 검증: 마지막 non-pad 위치는 pad 2개·8개에서 결과 동일 (True), 교재의 `[:, -1, :]`은 다름 (False).
---

## 5. 오류와 해결

## 5. 오류와 해결

| 증상 (오류 메시지) | 최소 입력 | 실제 tensor 상태·실패한 불변조건 | 원인 | 수정 후 검증 |
|---|---|---|---|---|
| `merge_pair` 결과에서 토큰이 사라짐 (에러 없음) | `merge_pair([5,5,5], (5,5), 99)` | 기대 `[99, 5]` → 실제 `[99]`. 입력에서 합치지 않은 토큰이 출력에 남아야 하는데 사라짐 | ① else에서 원래 토큰을 append하지 않음 ② `while i+1 < len(ids)` 조건 때문에 마지막 토큰을 처리하지 못함 | 루프를 `while i < len(ids)`로 바꾸고 범위 확인을 if 안으로 옮김. `[1,2,1,2,3]` → `[99,99,3]` 확인 |
| `AttributeError: 'dict' object has no attribute 'append'` | `BPETokenizer(300).train('aaabdaaabac')` | `id_to_token`이 list가 아니라 dict | 리스트로 착각해서 `append`를 씀 | `id_to_token[new_id] = new_token`. merges `[(101,101),(101,102),(260,261)]`이 손 계산과 일치. Day 2 17 passed |
| BPE 새 토큰 ID가 하나씩 밀림 | 같은 입력 | 첫 merge ID가 260이 아니라 261. encode의 `260 + k` 규칙이 깨짐 | `id_to_token[pair] = len(...) + 1`: 방향(ID → bytes)이 반대이고 `+1`이 붙음 | `new_id = len(id_to_token)`을 등록하기 **전에** 구하고, `id_to_token`·`token_to_id`·`merges` 세 곳을 모두 갱신 |
| causal mask가 적용되지 않음 (에러 없음) | `x` (1, 5, 4), `mask = triu(diagonal=1)` | weight 상삼각(미래)이 0이 아님. 미래 토큰을 바꾸면 과거 출력도 바뀜 | `masked_fill`은 새 텐서를 반환하는데 결과를 저장하지 않음 | `scores = scores.masked_fill(mask, -inf)`. 상삼각 0, 과거 출력 동일 True |
| `RuntimeError: Boolean value of Tensor with more than one value is ambiguous` | mask를 넘긴 호출 | 원소가 여러 개인 텐서를 `if mask:`로 참/거짓 판단 | `None` 확인을 텐서의 참/거짓으로 함 | `if mask is not None:` |
| `ValueError: not enough values to unpack (expected 2, got 1)` | `out, w = scaled_dot_product_attention(x, x, x)`, x (1, 3, 2) | 함수가 `context_vec` 하나만 반환 | 반환값 개수가 호출부와 다름 | `return context_vec, attn_weights`. weight 각 행의 합 1 확인. Day 4 10 passed |
| 분류 head 입력 크기 불일치 (규모를 바꾸면 실패) | Smoke backbone(emb 64)으로 `prepare_for_classification` | head 입력이 고정값이라 backbone 출력 (B, T, 64)와 맞지 않음 | emb_dim을 `BASE_CONFIG["emb_dim"]`으로 하드코딩함. 3단계(마지막 블록·final_norm 풀기)와 `return`도 빠짐 | 교체 전에 `model.out_head.in_features`로 읽음. 학습 parameter 50,050 / 121,090 (Smoke). Day 8 11 passed |
| pad만 있는 샘플에서 pad 위치를 읽음 (에러 없음) | `ids = [[0,0,0,0,0]]` | `lengths - 1 = -1`이라 마지막 칸(pad)을 읽음 | -1 인덱스가 "맨 뒤"로 해석됨 | `.clamp(min=0)`으로 위치 0 사용. pad 2개와 8개의 결과가 같음 (True) |

---

## 6. 참고와 AI 사용

AI 사용 자체는 감점 사유가 아닙니다. 사용 사실과 검증 과정을 기록합니다.

| 출처 (교재 / HINTS.md 단계 / 동료 / AI) | 질문·참고 내용 | 먼저 시도한 것 | 직접 검증한 방법 |
|---|---|---|---|
| 교재 2장, AI (Claude) | BPE pair 개념, `merge_pair`가 겹치지 않게 합치는 이유, `train` 루프의 5단계 | `"aaabdaaabac"` merge 순서를 손으로 계산. `merge_pair`를 while로 작성 | 손 계산 `[(101,101),(101,102),(260,261)]`과 출력 비교. Day 2 17 passed |
| AI (Claude) | `AttributeError: 'dict' ... 'append'` 원인 | `train` 루프를 직접 작성해 실행 | AI 힌트가 `id_to_token`을 리스트로 잘못 가정했음을 확인하고 dict 대입으로 수정 |
| 교재 2.6~2.8, AI (Claude) | stride·max_length의 역할, Dataset과 DataLoader의 차이 | 교재 코드를 따라 슬라이딩 윈도우 작성 | Day 3 6 passed. 위치가 다른 같은 token의 임베딩이 다름(False) 확인 |
| 교재 3장, AI (Claude) | 작성한 attention 코드 리뷰, (B, T, T) shape, √d_k와 mask의 순서 | `scaled_dot_product_attention` 직접 작성 | masked_fill 결과를 저장하지 않은 버그 수정. 상삼각 0, 미래 token을 바꿔도 과거 출력 동일(True). Day 4·5 22 passed |
| 교재 4장, AI (Claude) | LayerNorm을 묶는 축, Pre-LN 위치, 숏컷에서 크기가 같아야 하는 이유 | 퀴즈 답을 먼저 쓰고 피드백을 받음 | `nn.LayerNorm`과 일치(True). FFN/MHA 토큰 변경 실험. Day 6 13 passed |
| AI (Claude) | `calc_loss_batch`에서 flatten하는 이유, 초기 loss가 ln(V)인 이유 | `cross_entropy`에 logits를 그대로 넣어 봄 | 초기 loss 5.816 vs ln(300) 5.704. tiny-batch 5.850 → 0.0030. Day 7 28 passed |
| 교재 6장, AI (Claude) | `prepare_for_classification` 코드 리뷰, 마지막 non-pad 위치 찾기, 전부 pad인 경우 | 동결과 head 교체를 직접 작성 (emb_dim 하드코딩, 단계 누락) | AI가 보여 준 수정 코드는 붙여 넣지 않고 이유를 확인한 뒤 직접 작성. pad 2개·8개 결과 동일(True), `[:, -1, :]`은 False. Day 8 11 passed |
| AI (Claude) | 개념 정리 문장 검토 (attention, 생성, loss) | 직접 정리 문장을 쓴 뒤 맞는지 질문 | 틀린 부분(shape, softmax 순서, temperature와 argmax)을 교재와 대조해 고침 |


---

## 7. 회고

- 이해한 개념: 각 파라미터가 학습하는 것(임베딩 : 비슷한 의미를 가진 토큰 벡터가 가까워짐, W_Q: )
- 남은 질문: LayerNorm의 파라미터 의미, Final Layer Norm 이후 out? 역할
- 다시 구현할 때 확인할 것: 멀티헤드 어텐션 형상 변환
