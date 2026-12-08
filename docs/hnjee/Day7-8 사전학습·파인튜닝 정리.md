# Day 7–8 사전 학습 · 파인튜닝 정리

> 2026-12-08 실습 기록. 무엇을 했고, 무엇이 나왔고, 다음에 무엇을 해 볼지 정리했다.

---

## 0. 한눈에 보기

**부품 제작 → 조립 → 작게 돌려 보기(Smoke) → 조금 크게 돌려 보기(Light)**를 사전 학습과 파인튜닝 각각에 대해 진행했다.

| 단계 | 한 일 | 데이터 | 결과 | 저장 파일 |
|---|---|---|---|---|
| 1 | LLM 부품 구현·조립 (Day 2~7) | — | 테스트 통과 | `src/*.py` |
| 2-a | tiny-batch overfit (검증 2) | 무작위 가짜 문장 2개 | loss 5.718 → 0.003 | 없음 |
| 2-b | Smoke 사전 학습 (검증 3) | 리뷰 5,000자 | loss 5.75 → 4.4~4.5 | `smoke_ckpt.pth`, `loss_smoke.png` |
| 3 | 파인튜닝 코드 구현 (Day 8) | — | 테스트 11개 통과 | `src/finetune.py` |
| 4 | Smoke 파인튜닝 | 레이블 리뷰 2,000개 | Val 정확도 49.69% | 없음 |
| 5 | Light 사전 학습 | 리뷰 10만 자 | loss 7.06 → 5.44 | `light_ckpt.pth`, `loss_light.png` |
| 6 | Light 파인튜닝 | 레이블 리뷰 4,000개 | Val 정확도 56.25% | 없음 |
| A | Light 사전 학습 20 epoch | 리뷰 10만 자 | val loss 5.633 → 4.870, Ep 15부터 정체 | `light_ckpt_e20.pth`, `loss_light_e20.png`, `loss_light_e20_zoom.png` |
| A | 20 epoch 백본 파인튜닝 + 재평가 | 레이블 리뷰 4,000개 / test 3,000개 | test 62.50% (5 epoch 백본 63.03%와 차이 없음) | 없음 |
| B | 무작위(사전 학습 없음) Light 백본 파인튜닝 | 레이블 리뷰 4,000개 / test 3,000개 | test 62.20% | 없음 |
| C | Basic 사전 학습 10 epoch | 리뷰 150만 자 | val loss 8.16 → 5.495, 과적합 전 | `basic_ckpt.pth`(2 epoch), `basic_ckpt_e10.pth`, `loss_basic_e10.png` |
| C | Basic 백본 파인튜닝 | 레이블 리뷰 4,000개 / test 3,000개 | **test 65.97%** | 없음 |
| B-2 | 무작위 Basic 백본 파인튜닝 | 레이블 리뷰 4,000개 / test 3,000개 | test 62.13% | 없음 |

> **실험 전체 결론:** 파인튜닝만으로 약 62%가 나온다. 작은 사전 학습(Light 10만 자)은 epoch을 늘려도 여기에 아무것도 더하지 못했다. 충분한 데이터로 사전 학습하자(Basic 150만 자) 처음으로 **+3.8%p**의 효과가 나타났다. → [10-E. 실험 종합](#10-e-실험-종합)

---

## 1. LLM 틀 만들기 (Day 2~7)

GPT를 이루는 부품을 직접 구현하고 조립했다.

| Day | 구현 | 역할 |
|---|---|---|
| 2 | BPE tokenizer | 텍스트 → 숫자 ID |
| 3 | `GPTDatasetV1` | input과 target을 한 칸씩 어긋나게 자르기 |
| 4 | scaled dot-product attention | token끼리 정보를 섞기 |
| 5 | Multi-head attention | 여러 관점으로 attention + causal mask |
| 6 | LayerNorm, FeedForward, TransformerBlock | block 하나 완성 |
| 7 | `GPTModel.forward`, `generate_text_simple`, `calc_loss_batch` | 전체 모델, 생성, loss |

**모델 안에서 텐서가 흐르는 모양** (Smoke 설정, batch 2, 길이 8)
```
input ids        (2, 8)        token ID
tok_emb          (2, 8, 64)    token마다 64차원 벡터
pos_emb          (8, 64)       위치마다 64차원 벡터
tok + pos        (2, 8, 64)
trf_blocks[0,1]  (2, 8, 64)    통과해도 크기 유지
final_norm       (2, 8, 64)
out_head(logits) (2, 8, 300)   위치마다 "다음 token이 300개 중 무엇일지" 점수
```

---

## 2. Day 7: 학습이 되는지 검증

### 2-a. 검증 1: 학습 전 loss
- 초기 loss **5.846** ≈ ln(300) = 5.704
- 처음에는 300개 token을 거의 균등하게 찍는 상태라서, −ln(1/300) = ln(300)이 나와야 정상이다.

### 2-b. 검증 2: tiny-batch overfit (진짜 학습 아님)
- 무작위 token으로 만든 문장 2개를 200번 반복 학습
- loss **5.718 → 0.003**
- 확인한 것: forward → loss → backward → optimizer 흐름이 끊기지 않음
- 확인하지 못한 것: 일반화, causal mask가 올바른지 (mask가 틀려도 외우기는 됨)

### 2-c. 검증 3: Smoke 사전 학습 (진짜 학습)
- 데이터: NSMC 영화 리뷰 앞 **5,000자**, 어휘 300개, 1 epoch
- 샘플 270개, batch 4, 67 steps

| Step | Train loss | Val loss |
|---|---|---|
| 0 | 5.750 | 5.802 |
| 20 | 4.825 | 4.879 |
| 40 | 4.483 | 4.498 |
| 60 | 4.556 | 4.434 |

- 생성 결과: `이 영화는� �������� ��� ...`
  - 어휘 300개 중 merge token이 40개뿐이라 출력이 대부분 낱개 byte다. 한글 한 글자(3 byte)를 완성하지 못해서 `�`로 깨진다.
- **결론:** 파이프라인은 끝까지 돌고 loss도 내려감. 문장 품질은 기대하지 않는 단계.

---

## 3. Day 8: 파인튜닝 (감성 분류)

### 파인튜닝 구조
- 출력층을 `64 → 어휘 수`에서 `64 → 2`(부정/긍정)로 교체
- 모델 대부분을 **동결**하고, 마지막 Transformer block, final_norm, 분류 head만 학습
- 문장 전체 판단은 **마지막 non-pad token**의 출력으로 한다

### padding 검증
같은 문장 뒤에 pad를 2개 붙인 것과 8개 붙인 것을 비교했다.
```
마지막 non-pad 위치 : True    ← 직접 구현. pad 개수와 무관하게 같은 결과
교재의 [:, -1, :]   : False   ← 맨 끝(pad) 위치를 쓰면 결과가 달라짐
```

### 4. Smoke 파인튜닝
- 학습 parameter **50,050** / 전체 121,090
  - 전체가 140,160에서 줄어든 이유: 출력층이 64×300 = 19,200개에서 64×2+2 = 130개로 바뀜
- 리뷰 2,000개, 2 epoch

| | Train loss | Val loss | Val 정확도 |
|---|---|---|---|
| 시작 | 0.700 | 0.732 | |
| Ep 1 | 0.705 | 0.713 | 49.69% |
| Ep 2 | 0.691 | 0.699 | 49.69% |

- loss ≈ ln(2) = 0.693으로, 찍는 수준이다. 예시 5개 중 2개 정답.
- **원인:** 백본이 너무 약하다. 동결된 아래층이 넘겨주는 표현에 감정 정보가 거의 없다.

### 5. Light 사전 학습
- 데이터: 리뷰 **10만 자**, 어휘 1,000개 (제공 vocab), 5 epoch
- 샘플 train 1,282개 / val 128개, batch 8, 160 steps/epoch
- 파라미터 660,224개, 학습 시간 **17초** (CPU)

| 시점 | Train loss | Val loss | 생성 예시 (`이 영화는`으로 시작) |
|---|---|---|---|
| 시작 | 7.058 | 7.064 | |
| Ep 1 | 6.249 | 6.307 | `이는이는이는이이는...` |
| Ep 2 | 6.199 | 6.239 | `이는이는이는이는...` |
| Ep 3 | 6.064 | 6.155 | `는는는는는 OO이는는...` |
| Ep 4 | 5.687 | 5.825 | `ㅋㅋ 정말. 99. ... 아름다...` |
| Ep 5 | 5.440 | 5.633 | `건가 있는 이영화가 있는 이야기이 없는건가...` |

- 시작 loss 7.06 ≈ ln(1000) = 6.91로 정상
- 반복만 하던 출력에서 실제 한국어 단어와 조사가 나오기 시작함
- **5 epoch이 끝날 때도 loss가 빠르게 내려가는 중** → 아직 덜 배운 상태

### 6. Light 파인튜닝
- 학습 parameter **198,402** / 전체 532,482
- 리뷰 4,000개, 3 epoch

| | Train 정확도 | Val 정확도 |
|---|---|---|
| Ep 1 | 60.00% | 53.75% |
| Ep 2 | 62.50% | 56.56% |
| Ep 3 | 67.50% | 56.25% |

- Train loss는 0.80 → 0.48로 내려갔지만, Val loss는 0.69~0.71에서 멈춤 → **과적합 조짐**
- 예시 5개 중 4개 정답. "개재미없다"는 긍정으로 틀림

### Smoke vs Light 비교

| | Smoke 백본 | Light 백본 |
|---|---|---|
| 사전 학습 데이터 | 5,000자, 1 epoch | 10만 자, 5 epoch |
| 어휘 | 300 | 1,000 |
| 학습 전 loss (= ln(어휘 수)) | 5.70 | 6.91 |
| 사전 학습 최종 Val loss (token당) | 4.434 | 5.633 |
| token 1개당 글자 수 | 0.57 | 1.20 |
| **글자당 Val loss** (token당 loss ÷ 글자/token) | **약 7.8** | **약 4.7** |
| 생성 문장 | `�����` | 한국어 단어가 나옴 |
| 파인튜닝 Val 정확도 | 49.69% | **56.25%** |

→ 사전 학습을 더 잘한 백본에서 분류 정확도가 올랐다. 사전 학습 효과가 작게나마 보인다.

### 주의: token당 loss는 Smoke가 더 낮은데 왜 Light가 더 잘 배운 건가?
**어휘 크기가 다르면 token당 loss를 직접 비교할 수 없다.**
1. **후보 수가 다르다.** Smoke는 300개, Light는 1,000개 중에서 고른다. 아무것도 모를 때의 loss부터 5.70과 6.91로 다르다. 3지선다와 10지선다 점수를 비교하는 셈이다.
2. **token 하나가 담는 양이 다르다.** Smoke의 token은 대부분 byte 조각(0.57글자)이라, "한글 3 byte 중 다음 byte" 같은 쉬운 문제가 많다. Light의 token은 1.2글자라 "다음 글자나 단어"를 맞혀야 한다.

같은 텍스트 기준인 **글자당 loss**로 바꾸면 Light(4.7)가 Smoke(7.8)보다 훨씬 낮다. 즉 Light가 같은 리뷰를 훨씬 덜 틀리게 예측한다.

> 글자/token은 val 앞 2만 자를 제공 vocab 파일로 쪼개 측정했다. Smoke 체크포인트는 노트북에서 직접 학습한 tokenizer를 썼으므로 근사값이다.

### loss와 정확도의 차이 (파인튜닝)
파인튜닝은 둘 다 2지선다라 loss를 직접 비교할 수 있다.
- **정확도:** 확률이 높은 쪽을 골랐을 때 맞았는지만 본다.
- **loss:** 정답에 얼마나 확신했는지까지 본다. 정답 확률을 p라 하면 −ln(p).

| 정답 "긍정"에 대한 예측 확률 | 정확도 | loss |
|---|---|---|
| 0.95 | 맞음 | 0.05 |
| 0.51 | 맞음 | 0.67 |
| 0.49 | 틀림 | 0.71 |
| 0.05 | 틀림 | 3.00 |

Light 파인튜닝은 Val 정확도가 56%인데 Val loss는 0.69~0.71로 ln(2) = 0.693 근처다. 맞힌 것도 대부분 겨우 맞혔고, 가끔 확신하고 틀린다는 뜻이다.
- **loss:** 학습이 실제로 줄이는 값이다(미분 가능). 같은 어휘, 같은 문제끼리만 비교한다.
- **정확도:** 사람이 보는 최종 성적이다(미분 불가라 학습에 직접 쓰지 않음).

> 참고: 학습 중 출력되는 정확도는 `eval_iter=5` 설정이라 val 일부 batch로만 계산한다. 1~2%p 차이는 우연일 수 있다.

---

## 7. `data/` 폴더에 남은 것

**직접 만든 결과물**

| 파일 | 단계 | 내용 |
|---|---|---|
| `smoke_ckpt.pth` | 2-c | Smoke 사전 학습 가중치 |
| `loss_smoke.png` | 2-c | Smoke loss 그래프 |
| `light_ckpt.pth` | 5 | Light 사전 학습 가중치 (5 epoch 최종) |
| `loss_light.png` | 5 | Light loss 그래프 |
| `light_ckpt_e20.pth` | A | Light 사전 학습 가중치 (20 epoch) |
| `loss_light_e20.png`, `loss_light_e20_zoom.png` | A | Light 20 epoch loss 그래프, 확대 그래프 |
| `nsmc_bpe_vocab_basic.json` | C | Basic tokenizer 어휘 (직접 학습, 682초). 다음 실행부터는 BPE 학습을 건너뜀 |
| `basic_ckpt.pth` | C | Basic 사전 학습 가중치 (2 epoch) |
| `basic_ckpt_e10.pth` | C | Basic 사전 학습 가중치 (10 epoch) |
| `loss_basic.png`, `loss_basic_e10.png` | C | Basic loss 그래프 (2 epoch, 10 epoch) |
| (없음) | 4, 6, A, B, C, B-2 | 파인튜닝한 분류 모델은 저장 안 됨 |

그래프 중 문서에 쓴 것은 `docs/hnjee/img/`에 복사해 두었다 (`data/`는 git에 안 올라가므로).

**처음부터 있던 재료**

| 파일 | 용도 |
|---|---|
| `nsmc_lm_train.txt`, `nsmc_lm_val.txt` | 사전 학습용 텍스트 (레이블 없음) |
| `nsmc_sentiment_*.jsonl` | 파인튜닝용 리뷰 + 긍정/부정 레이블 |
| `nsmc_bpe_vocab_smoke.json`, `nsmc_bpe_vocab_light.json` | 제공된 tokenizer 어휘 |
| `ratings_train.txt`, `ratings_test.txt` | NSMC 원본 |

- `.gitignore`가 `*.pth`, `data/*.png` 등을 제외하므로, **결과물은 git에 커밋되지 않고 이 컴퓨터에만 남는다.**
- 커널을 재시작하면 메모리 안의 변수(`light_model`, `light_clf` 등)는 사라진다. 체크포인트는 파일이라 남는다.

---

## 8. 중간에 만난 문제와 해결

| 증상 | 원인 | 해결 |
|---|---|---|
| `NameError: name 'F' is not defined` (테스트) | `train.py`에서 `F.cross_entropy`를 쓰는데 import 안 함 | `import torch.nn.functional as F` 추가 |
| 커널 크래시 (Day 7 첫 모델 셀) | torch 2.15 + macOS 14.5 조합에서 MPS(GPU)의 `Linear`가 프로세스를 죽임 | 셀 3에서 `DEVICE = torch.device('cpu')` |
| `NameError: create_dataloader_v1` | 커널 재시작 후 Day 3 import 셀을 안 돌림 | 검증 3 셀에 `from dataset import create_dataloader_v1` 추가 |

- 테스트는 `gpt-lab` conda 환경에서 실행해야 한다 (base에는 pytest 없음).

---

## 9. 학습 곡선 읽는 법: 언제 멈추고, 언제 과적합인가

### 핵심 1: val loss의 "감소량"을 본다
loss 값 자체보다 **직전 epoch보다 얼마나 줄었나**가 중요하다. Light 20 epoch 실험의 epoch별 마지막 Val loss:

| Epoch | Val loss | 직전 대비 | 상태 |
|---|---|---|---|
| 3 | 6.155 | −0.08 | |
| 4 | 5.825 | −0.33 | |
| **5** | **5.633** | **−0.19** | ← 원래 실험은 여기서 멈춤 |
| 6 | 5.324 | −0.31 | |
| 7 | 5.162 | −0.16 | 크게 줄어드는 구간 |
| 8 | 5.104 | −0.06 | |
| 9 | 5.027 | −0.08 | |
| 10 | 4.993 | −0.03 | 감소 폭이 작아짐 |
| 11 | 4.951 | −0.04 | |
| 12 | 4.917 | −0.03 | |
| 13 | 4.905 | −0.01 | |
| 14 | 4.878 | −0.03 | |
| 15 | 4.886 | **+0.01** | 처음으로 오름 |
| 16 | 4.875 | −0.01 | |
| 17 | 4.862 | −0.01 | 최저점 |
| 18 | 4.873 | +0.01 | |
| 19 | 4.870 | −0.00 | 오르락내리락 = 정체 |
| 20 | 4.870 | 0.00 | |

세 가지 상황으로 나눠 읽는다.
1. **아직 덜 배움:** 마지막 epoch에도 val이 크게 줄고 있다. 원래 5 epoch 실행이 그랬다(−0.19, 그 전 −0.33). → 더 돌릴 가치가 있다.
2. **다 배움:** val 변화가 측정 오차 수준(±0.01~0.02)에서 오르락내리락한다. Ep 15 이후가 그랬다. → 더 돌려도 효과가 없다.
   - val loss는 batch 5개(`eval_iter=5`)로만 측정해서 원래 ±0.01~0.02쯤 흔들린다. **변화가 이보다 작으면 "변화 없음"으로 본다.**
3. **확실한 과적합:** val이 몇 epoch 연속 꾸준히 오른다. 이번 실험은 여기까지 가지 않았다.

### 핵심 2: 과적합 진단은 train과 val을 함께 본다
val이 멈췄다는 것만으로는 과적합이라고 할 수 없다. **train이 계속 내려가는지 확인해야** 과적합과 과소적합을 구분할 수 있다.

| train loss | val loss | 진단 | 의미 |
|---|---|---|---|
| ↓ 내려감 | ↓ 내려감 | **잘 배우는 중** | 계속 학습 |
| ↓ 계속 내려감 | → 정체 또는 ↑ 오름 | **과적합** | 학습 데이터만 외우는 중. 멈출 때 |
| → 정체 | → 정체 | **과소적합 (덜 배움)** | 모델이 너무 작거나, learning rate가 맞지 않거나, 코드 버그 |
| ↑ 오름 | ↑ 오름 | **학습이 망가짐** | learning rate가 너무 큼, 버그 |

- **train loss:** "학습 데이터를 배우고 있나?" 학습 데이터는 계속 보니까 거의 항상 내려간다. **train만 봐서는 언제 멈출지 알 수 없다.**
- **val loss:** "배운 게 새 데이터에도 통하나?" 우리가 실제로 원하는 성능이다.
- **과적합의 정의:** train은 계속 좋아지는데(↓) val은 더 이상 좋아지지 않는(→ 또는 ↑) 상태. 정의 자체가 둘의 관계다.
- train과 val의 **간격이 벌어지는 것 자체는 문제가 아니다.** Ep 10에도 간격은 0.57이었지만 val은 여전히 줄고 있었다. 문제가 되는 순간은 **val이 더 이상 줄지 않을 때**다.

### 역할 정리
| 하려는 것 | 기준 |
|---|---|
| 언제 멈출지, 어떤 모델을 쓸지 | **val loss** (가장 낮을 때의 모델을 쓴다) |
| 지금 상태 진단 (과적합인지, 덜 배웠는지) | **train과 val을 함께** |

### 이번 실습에 적용
| 구간 | train | val | 진단 |
|---|---|---|---|
| Light 사전 학습, 5 epoch 끝 | ↓ | ↓ (−0.19) | 잘 배우는 중인데 멈춤 → 더 돌리자 |
| Light 사전 학습, Ep 15~20 | ↓ (4.08 → 3.83) | → (4.86~4.89) | 과적합 시작 |
| Light 파인튜닝 (5 epoch 백본) | ↓ (0.80 → 0.48) | → (0.69~0.71) | 과적합 |
| Light 파인튜닝 (20 epoch 백본) | ↓ (0.89 → 0.45) | → (0.67~0.70) | 과적합 |
| Basic 사전 학습, 2 epoch 끝 | ↓ | ↓ (−0.43), 간격 0.05 | 한창 배우는 중인데 멈춤 → 더 돌리자 |
| Basic 사전 학습, 10 epoch 끝 | ↓ (5.04) | ↓ (−0.01), 간격 0.46 | 정체 직전. 과적합은 아직 아님 |
| Basic 파인튜닝 | ↓ (0.77 → 0.38~0.45) | ↑ (0.621 → 0.711) | 과적합. Ep 3은 오히려 나빠짐 |

### 직접 판단할 때 체크리스트
1. 마지막 epoch에 val이 **측정 오차보다 크게** 줄었나? → 그렇다면 더 돌려 볼 가치가 있다.
2. 최근 몇 epoch 동안 val이 **±0.01~0.02 안에서만** 움직이나? → 다 배운 것이다.
3. 그동안 train은 계속 내려가나? → 그렇다면 과적합. 둘 다 멈췄다면 과소적합.
4. val이 **몇 epoch 연속 오르나**? → 확실한 과적합. 가장 낮았던 지점의 모델을 쓴다.

> epoch 수는 처음부터 정답을 알 수 없다. **넉넉하게 돌려 놓고 val 곡선을 보고 판단하는 것**이 일반적이다. 20 epoch도 "1분이면 부담 없으니 과적합 지점이 보일 만큼 길게"라는 어림값이었다.

---

## 10. 추가 실험 (A, B, C, B-2)

| 실험 | 질문 | 결과 |
|---|---|---|
| A | 같은 데이터로 사전 학습을 더 오래 하면 분류가 좋아지나? | 아니다 (63.03% → 62.50%) |
| B | 사전 학습 자체가 분류에 도움이 되나? (Light) | 거의 안 된다 (무작위 62.20%) |
| C | 데이터와 모델을 키우면(Basic) 좋아지나? | 좋아진다 (65.97%) |
| B-2 | C의 개선은 사전 학습 덕분인가, 모델 크기 덕분인가? | 사전 학습 덕분 (무작위 Basic 62.13%) |

모든 분류 평가는 **같은 test 리뷰 3,000개**로 했다. 파인튜닝 설정도 모두 같다(리뷰 4,000개, 3 epoch, seed 42, lr 5e-4).

### 실험 A: Light 사전 학습 epoch 늘리기
같은 10만 자를 더 많이 반복한다. Light 사전 학습 셀에서:
```python
num_epochs=20,                        # LIGHT_TRAIN['num_epochs'] 대신
ckpt_path='data/light_ckpt_e20.pth',  # 기존 5 epoch 파일 보존
```
감성 분류 셀에서는 불러오는 경로를 `data/light_ckpt_e20.pth`로 바꾼다.
- [x] val loss가 언제부터 멈추거나 오르는지 확인 (과적합 시작 지점) → Ep 14~15부터 정체
- [x] 생성 문장이 얼마나 자연스러워지는지 → 리뷰 표현이 나오기 시작함
- [x] 분류 정확도 비교 → **차이 없음** (test 3,000개: 63.03% vs 62.50%)

| 사전 학습 epoch | 최종 Train loss | 최종 Val loss | 분류 정확도 (val 800개) | 분류 정확도 (test 3,000개) | 메모 |
|---|---|---|---|---|---|
| 5 | 5.440 | 5.633 | 59.88% | **63.03%** | 기본. 끝날 때도 val이 크게 줄던 중 |
| 20 | 3.825 | 4.870 | 60.75% | **62.50%** | 67초. Ep 14~15부터 val 정체 (최저 4.862 @ Ep 17) |

> **결론: 사전 학습을 20 epoch으로 늘려 언어 모델은 확실히 좋아졌지만(val loss −0.76), 감성 분류 성능은 좋아지지 않았다.**

### A-1. 20 epoch 사전 학습 결과 (2026-12-08)

![20 epoch loss 곡선](img/loss_light_e20.png)

원래 그래프는 y축이 3.8~7.1이라 Ep 10 이후 val 변화가 보이지 않는다. val만 확대하고 변화량을 막대로 그린 그래프:

![20 epoch loss 확대](img/loss_light_e20_zoom.png)

- 왼쪽: Ep 14 이후 점들이 거의 다 회색 띠(최저점 + 0.02) 안에 있다. 최저점은 Ep 17.4(4.862)지만 Ep 14~20은 사실상 같은 성능이다.
- 오른쪽: Ep 2.5~6은 막대가 크게 내려감(한창 배우는 중) → Ep 6~12는 점점 짧아짐 → Ep 14 이후는 회색 띠(±0.02) 안에서 파랑·빨강이 섞임(정체).
- 막대 하나는 epoch 하나가 아니라 측정 한 번이다(100 step마다 측정, 1 epoch = 160 step이라 epoch당 약 1.6번).
- 그래프 코드는 노트북의 "실험 A — 20 epoch loss 곡선 확대해서 보기" 셀. 한글 표시를 위해 `plt.rcParams['font.family'] = 'NanumGothic'` 필요.

정리:
- Val loss가 5.633에서 4.870으로 0.76 내려감. 어휘가 같으니 그대로 비교해도 된다.
- Ep 15부터 val 변화가 ±0.01 수준(측정 오차 안)이 되고, train만 계속 내려감 → 과적합 시작. 이 데이터와 모델로는 **epoch 15 근처가 한계**.
- 체크포인트는 epoch마다 덮어쓰므로 `light_ckpt_e20.pth`는 Ep 20 상태(4.870)다. 최저점(4.862)과 차이는 0.008이라 무시해도 된다.
- 생성 문장 변화:

| 시점 | 생성 예시 (`이 영화는`으로 시작) |
|---|---|
| Ep 5 | `건가 있는 이영화가 있는 이야기이 없는건가...` |
| Ep 10 | `거지않고 싶다 ... 이 아깝다. ... ㅋㅋ` |
| Ep 16 | `수준이 아깝다... 이 없다. ... 로맨스러운 영화였음이 아름다운 영화는` |
| Ep 20 | `아니고싶은 영화였네요. ㅠㅠ ... 이 너무 재밌어요 ... 9점이` |

  "아깝다", "너무 재밌어요", "9점" 같은 감정·평점 표현을 배웠다. `ㅇㅇㅇㅉ`, `ㅜㅜㅜ` 같은 반복은 greedy 생성(항상 가장 확률 높은 token 선택)의 한계다. temperature / top-k로 완화할 수 있다.

### A-2. 20 epoch 백본으로 파인튜닝
파인튜닝 설정은 5 epoch 때와 똑같이 맞췄다(리뷰 4,000개, 3 epoch, seed 42, lr 5e-4). 그래야 차이를 백본 탓으로 볼 수 있다.

학습 중 출력 (val은 320개, train은 80개 기준):

| | 5 epoch 백본 | 20 epoch 백본 |
|---|---|---|
| Val 정확도 (Ep 1 / 2 / 3) | 53.75 / 56.56 / 56.25% | 55.94 / 60.00 / 57.19% |
| Val loss (Ep 3 구간) | 0.685 ~ 0.712 | 0.668 ~ 0.686 |
| Train 정확도 (마지막) | 67.50% | 78.75% |
| 예시 5개 중 정답 | 4개 ("개재미없다"를 긍정으로 틀림) | 4개 ("개재미없다"는 맞히고 "귀여운 캐릭터들도…"를 틀림) |

- Val loss가 처음으로 ln(2) = 0.693 아래로 꾸준히 내려갔다. 정답 쪽 확신이 아주 조금 늘었다.
- Train loss 0.89 → 0.45, Val loss 0.67~0.70 정체, Train/Val 정확도 간격 확대(78.75 vs 57.19) → **이번에도 과적합**. 백본이 좋아지니 학습 데이터를 더 빨리 외웠다.
- 정확도 1~3%p 차이는 측정 오차 안이라, 이 출력만으로는 판단할 수 없었다. → A-3에서 다시 측정.

### A-3. 큰 데이터로 다시 평가
학습은 다시 하지 않고, 두 분류 모델을 val 800개 전체와 test 3,000개로 다시 평가했다. test는 학습에도, 학습 중 평가에도 쓰지 않은 데이터다.

```python
from finetune import calc_accuracy_loader

def eval_loader(path, n):
    rows = load_sentiment_jsonl(path, limit=n)
    ds = NSMCDataset(rows, light_tok, max_length=LIGHT_CONFIG['context_length'],
                     pad_token_id=light_tok.get_pad_id())
    return DataLoader(ds, batch_size=64, shuffle=False)

val_full = eval_loader('data/nsmc_sentiment_val.jsonl', 800)
test_3k  = eval_loader('data/nsmc_sentiment_test.jsonl', 3000)

for name, m in [('5 epoch 백본', light_clf), ('20 epoch 백본', light_clf_e20)]:
    va = calc_accuracy_loader(val_full, m, DEVICE, num_batches=None, pad_token_id=light_tok.get_pad_id())
    te = calc_accuracy_loader(test_3k, m, DEVICE, num_batches=None, pad_token_id=light_tok.get_pad_id())
    print(f'{name}: val 800개 {va*100:.2f}% | test 3,000개 {te*100:.2f}%')
```

| | val 800개 | test 3,000개 |
|---|---|---|
| 5 epoch 백본 | 59.88% | **63.03%** |
| 20 epoch 백본 | 60.75% | **62.50%** |
| 차이 | +0.87%p | −0.53%p |

- 레이블 비율: val 긍정 48%, test 긍정 51%로 거의 반반이다. 63%는 한쪽으로 찍어서 나온 점수가 아니라 실제로 배운 결과다.
- test 3,000개의 측정 오차는 약 ±1.7%p(95% 기준). 두 차이 모두 이 안이고, val과 test에서 방향도 엇갈린다. → **차이 없음.**

### A-4. 실험 A에서 배운 것
1. **사전 학습이 좋아져도 분류가 좋아진다는 보장은 없다.** 가능한 이유:
   - Ep 5→20에서 더 배운 건 주로 "다음 글자·조사 맞히기"라서, 감정 판단에 필요한 표현과는 거리가 있을 수 있다.
   - 파인튜닝 쪽이 병목일 수 있다. 리뷰 4,000개로 마지막 block 하나만 학습하는 설정이라, 두 경우 모두 과적합이 먼저 왔다.
   - 모델 자체가 작다(emb 128, layer 2).
2. **작은 측정은 믿기 어렵다.** 같은 모델인데 학습 중 출력(320개)은 56~57%, val 800개는 60~61%, test 3,000개는 62~63%였다. 학습 중 출력만 보고 "20 epoch이 1%p 낫다"고 했다면 틀린 결론이었다. **비교는 충분히 큰 데이터로, 같은 기준으로 해야 한다.**

| 평가 데이터 수 | 정확도 60% 근처의 측정 오차 (95%) |
|---|---|
| 80개 (학습 중 train 정확도) | 약 ±11%p |
| 320개 (학습 중 val 정확도) | 약 ±5%p |
| 800개 | 약 ±3.4%p |
| 3,000개 | 약 ±1.7%p |

### 실험 B: 사전 학습 효과 직접 확인
실험 A로 "5 epoch이나 20 epoch이나 같다"는 건 알았다. 그런데 **사전 학습 자체가 도움이 되긴 했는지**는 아직 모른다. 사전 학습을 안 한 무작위 초기화 백본으로 똑같이 파인튜닝하고, **같은 test 3,000개**로 잰다.
```python
# 실험 B — 사전 학습 없는(무작위 초기화) 백본으로 같은 파인튜닝
set_seed(42)
random_backbone = GPTModel(LIGHT_CONFIG).to(DEVICE)       # load_checkpoint 없음
rand_clf, _ = run_sentiment(random_backbone, light_tok, LIGHT_CONFIG,
                            n_train=4000, n_val=800, epochs=3)

te = calc_accuracy_loader(test_3k, rand_clf, DEVICE, num_batches=None, pad_token_id=light_tok.get_pad_id())
print(f'무작위 백본: test 3,000개 {te*100:.2f}%   (비교: 5 epoch 63.03% / 20 epoch 62.50%)')
```
- [x] 무작위 백본 test 정확도: **62.20%**
- 미리 정한 해석 기준
  - 50% 근처라면: 사전 학습이 분류 성능 대부분(약 +13%p)을 만들어 줬다.
  - **60% 근처라면: 이 규모에서는 사전 학습 효과가 작고, 파인튜닝이 대부분을 배웠다.** ← 이쪽

| 백본 | test 3,000개 |
|---|---|
| 무작위 (사전 학습 없음) | 62.20% |
| Light 5 epoch | 63.03% |
| Light 20 epoch | 62.50% |

차이가 1%p 미만으로 오차 범위 안이다. **Light 사전 학습은 분류에 거의 기여하지 못했다.** 실험 A에서 "5 epoch이나 20 epoch이나 같다"가 나온 이유도 이것으로 설명된다. 애초에 기여가 없었다.

학습 과정:
- Val loss는 0.68~0.74로 거의 내내 ln(2) = 0.693 근처 또는 위였다.
- Ep 3에 val loss가 0.684 → 0.743으로 오르고 val 정확도가 60.62% → 54.37%로 떨어졌다 → 과적합.

**언어를 모르는 모델이 어떻게 62%나 맞힐까?**
- 무작위 초기화여도 token embedding은 **token마다 서로 다른 벡터**다. 의미는 없어도 "재밌" token과 "최악" token은 구분된다.
- 학습 가능한 마지막 block과 분류 head가 "이 벡터가 섞여 있으면 긍정, 저 벡터면 부정"을 리뷰 4,000개에서 직접 배울 수 있다. 일종의 "어떤 단어가 들어 있나"로 판단하는 방식이다.
- 그래서 **약 62%는 파인튜닝만으로 나오는 기본 점수**다. 사전 학습의 효과는 이 점수보다 얼마나 높은지로 재야 한다.

### 실험 C: 데이터와 모델 늘리기 (Basic)

#### C-1. Basic 설정
| | Light | Basic |
|---|---|---|
| 사전 학습 데이터 | 10만 자 | **150만 자** (15배) |
| 어휘 | 1,000 | 3,000 |
| 모델 | emb 128, layer 2, ctx 64 | emb 192, layer 4, ctx 128 |
| 파라미터 | 66만 | **295만** (4.5배) |
| 샘플 / steps per epoch | 1,282 / 160 | 6,281 / 392 |

- `RUN_BASIC = True`로 실행. BPE 학습 682초(약 11분) + encode 334초(약 6분)가 걸렸다. 어휘는 `data/nsmc_bpe_vocab_basic.json`에 저장되어 다음부터는 BPE 학습을 건너뛴다. encode는 매번 다시 한다.
- 노트북 기본값은 2 epoch(`BASIC_TRAIN`). 2 epoch 결과를 보고 8 epoch을 **이어서** 학습해 총 10 epoch을 만들었다.

#### C-2. 2 epoch 결과: 한창 배우는 중
| | Train | Val |
|---|---|---|
| 시작 | 8.156 | 8.162 (≈ ln(3000) = 8.01) |
| Ep 2 끝 | 6.759 | 6.805 |

- 마지막 구간 val 감소 −0.43, train/val 간격 0.05 → 원래 Light 5 epoch처럼 **한창 배우는 중에 멈춘** 상태.
- Ep 2 생성: `잘한 느낌을 보고 ... 이 아니라, 이것은 이지. 정말 재미있다.` → 문장 구조가 벌써 Light 20 epoch보다 자연스럽다.

#### C-3. 8 epoch 이어서 학습 (총 10 epoch)
커널에 남아 있던 `basic_model`, `opt`, `tr`, `va`를 그대로 써서 BPE·encode(17분)를 건너뛰었다.
```python
# 실험 C — Basic 사전 학습 이어서 8 epoch 더 (총 10 epoch)
t0 = time.time()
basic_hist_more = train_model_simple(basic_model, tr, va, opt, DEVICE,
                                     num_epochs=8,
                                     eval_freq=BASIC_TRAIN['eval_freq'], eval_iter=BASIC_TRAIN['eval_iter'],
                                     start_context='이 영화는', tokenizer=basic_tok,
                                     grad_clip=BASIC_TRAIN['grad_clip'],
                                     ckpt_path='data/basic_ckpt_e10.pth')
print(f'총 {time.time()-t0:.0f}초')

# 앞의 2 epoch 기록과 이어 붙여 전체 곡선 그리기
tl = basic_hist[0] + basic_hist_more[0]
vl = basic_hist[1] + basic_hist_more[1]
seen = basic_hist[2] + [s + basic_hist[2][-1] for s in basic_hist_more[2]]
plot_losses(torch.linspace(0, 10, len(tl)), seen, tl, vl, path='data/loss_basic_e10.png');
```
- `opt`를 다시 만들지 않는다. AdamW가 기억하는 상태(기울기 평균 등)를 이어서 쓰는 게 처음부터 10 epoch 돌린 것과 가장 비슷하다.
- 출력의 epoch 번호는 Ep 1부터 다시 시작한다(실제 epoch = 출력 번호 + 2).
- 8 epoch에 610초(epoch당 약 76초).

![Basic 10 epoch loss 곡선](img/loss_basic_e10.png)

| 실제 Epoch | Train | Val | 직전 대비 | 간격 (Val − Train) |
|---|---|---|---|---|
| 2 | 6.759 | 6.805 | | 0.05 |
| 3 | 5.985 | 6.117 | −0.69 | 0.13 |
| 4 | 5.642 | 5.830 | −0.29 | 0.19 |
| 5 | 5.450 | 5.692 | −0.14 | 0.24 |
| 6 | 5.316 | 5.609 | −0.08 | 0.29 |
| 7 | 5.233 | 5.561 | −0.05 | 0.33 |
| 8 | 5.172 | 5.525 | −0.04 | 0.35 |
| 9 | 5.077 | 5.504 | −0.02 | 0.43 |
| 10 | 5.040 | **5.495** | **−0.01** | 0.46 |

(Ep 3의 −0.69에는 이전 셀의 마지막 측정 뒤에 남아 있던 184 step이 포함되어 있다.)

- 감소 폭이 −0.69 → −0.29 → … → −0.01로 빠르게 줄었다 → **정체 직전.** 이 데이터와 모델로는 10 epoch 근처가 효율적인 지점.
- 15번 측정 내내 val이 **한 번도 오르지 않았다.** Light 20 epoch은 Ep 15부터 오르락내리락했다.
- 간격도 0.46으로 Light 20 epoch(1.05)보다 작다. **데이터가 많을수록 외우기가 늦게 온다.**

생성 문장 변화:

| 실제 Epoch | 생성 예시 (`이 영화는`으로 시작) |
|---|---|
| 3 | `잘만들었으면.. 정말 재밌다!! ... 내가 본거운 영화중이 아닌데...` |
| 5 | `처음으로 가까운영화.. 정말 재미없다 이런영화.. 정말 재미없고...` |
| 6 | `아니다. ... 그리고, 그리고, 연출, 그리고, 그리고, ...` |
| 8 | `처음부터 끝까지 봤지만 정말 재미있었으면.. 정말 잘생겼다!! 이 영화를 만들다니..` |
| 10 | `처음부터 끝까지 봤지만 그래도 ... 그런지 모르겠다. 아픈 영화 ...` |

"처음부터 끝까지 봤지만", "이 영화를 만들다니.." 같은 리뷰 특유의 표현과 문장 구조가 나온다. `그리고, 그리고, …` 같은 반복은 greedy 생성의 한계다.

#### C-4. 글자당 loss 비교 (사전 학습)
| | token당 Val loss | 글자/token | **글자당 Val loss** |
|---|---|---|---|
| Light 5 epoch | 5.633 | 1.20 | 4.69 |
| Light 20 epoch | 4.870 | 1.20 | 4.05 |
| Basic 2 epoch | 6.805 | 1.70 | 4.01 |
| **Basic 10 epoch** | 5.495 | 1.70 | **3.24** |

- Basic은 2 epoch만에 Light 20 epoch을 따라잡았고, 10 epoch에서는 훨씬 앞섰다.
- **사전 학습 기준으로는 epoch 늘리기보다 데이터·모델 늘리기가 확실히 효과적.**
- 근사값이다. Basic은 val 텍스트 전체를, Light는 앞 1만 자를 val로 썼다.

#### C-5. Basic 백본으로 감성 분류
```python
basic_backbone = GPTModel(BASIC_CONFIG).to(DEVICE)
load_checkpoint(basic_backbone, None, 'data/basic_ckpt_e10.pth', DEVICE)

set_seed(42)
basic_clf, val_rows = run_sentiment(basic_backbone, basic_tok, BASIC_CONFIG,
                                    n_train=4000, n_val=800, epochs=3)
show_predictions(basic_clf, basic_tok, val_rows, BASIC_CONFIG['context_length'])

# tokenizer가 다르므로 Basic tokenizer로 test loader를 새로 만든다 (리뷰 3,000개는 같음)
rows = load_sentiment_jsonl('data/nsmc_sentiment_test.jsonl', limit=3000)
test_3k_basic = DataLoader(NSMCDataset(rows, basic_tok, max_length=BASIC_CONFIG['context_length'],
                                       pad_token_id=basic_tok.get_pad_id()),
                           batch_size=64, shuffle=False)
te = calc_accuracy_loader(test_3k_basic, basic_clf, DEVICE, num_batches=None,
                          pad_token_id=basic_tok.get_pad_id())
```

| | Light 5 epoch 백본 | Basic 10 epoch 백본 |
|---|---|---|
| **test 3,000개** | 63.03% | **65.97%** (+2.9%p) |
| 무작위 백본 대비 | +0.8%p | **+3.8%p** |
| Val loss 최저 | 0.685 | **0.621** |
| Ep 1 Val 정확도 | 53.75% | 62.50% |
| Ep 3 Train / Val 정확도 | 67.50% / 56.25% | 86.25% / 64.69% |

- 처음으로 오차 범위(두 모델 차이 기준 약 ±2.4%p)를 넘는 개선이 나왔다.
- Val loss가 처음으로 ln(2) = 0.693보다 **확실히** 아래(0.62~0.66)로 내려갔다. 확신을 갖고 맞히기 시작했다.
- **과적합은 더 심해졌다.** Val loss가 Ep 2 초반 0.621에서 Ep 3 중반 0.711로 올랐다. 학습 가능 parameter가 445,058개(Light의 2.2배)라 리뷰 4,000개를 더 빨리 외운다. **Basic은 파인튜닝을 2 epoch만 하는 게 나았을 수 있다.**

**주의: 이 개선이 전부 사전 학습 덕분일까?** Light와 Basic은 사전 학습 말고도 다르다.

| 차이 | Light | Basic |
|---|---|---|
| 학습 가능 parameter | 198,402 | 445,058 |
| tokenizer | 어휘 1,000 | 어휘 3,000 |
| context 길이 | 64 | 128 |
| ctx보다 긴 test 리뷰 | **8.8%** (뒷부분 잘림) | 0% |

`NSMCDataset`은 긴 리뷰를 앞부분만 남기고 자른다. Light에서는 test 리뷰의 8.8%가 잘려, "처음엔 기대했는데… 결국 최악" 같은 리뷰의 결론을 못 본다. → **실험 B-2로 확인.**

### 실험 B-2: Basic 크기의 무작위 백본
C의 +3.8%p 중 얼마가 사전 학습 덕분이고 얼마가 모델 크기·tokenizer·context 길이 덕분인지 나눠 보기 위한 실험.
```python
set_seed(42)
random_basic = GPTModel(BASIC_CONFIG).to(DEVICE)          # load_checkpoint 없음
rand_basic_clf, _ = run_sentiment(random_basic, basic_tok, BASIC_CONFIG,
                                  n_train=4000, n_val=800, epochs=3)
te = calc_accuracy_loader(test_3k_basic, rand_basic_clf, DEVICE, num_batches=None,
                          pad_token_id=basic_tok.get_pad_id())
```

| 백본 | 크기 | 사전 학습 | test 3,000개 |
|---|---|---|---|
| 무작위 | Light | 없음 | 62.20% |
| **무작위** | **Basic** | **없음** | **62.13%** |
| Basic 10 epoch | Basic | 150만 자 × 10 | 65.97% |

- **무작위 백본끼리는 크기와 상관없이 같다** (62.20% vs 62.13%). 모델 크기, 어휘, 리뷰 잘림은 결과에 영향을 주지 않았다.
- 따라서 **+3.8%p는 Basic 사전 학습의 순수 효과**다.

학습 과정에서도 차이가 보인다.

| | Basic 무작위 (B-2) | Basic 사전 학습 (C) |
|---|---|---|
| Val loss 범위 | 0.69 ~ 0.77 | 0.62 ~ 0.71 |
| Ep 1 Val 정확도 | 49.06% (찍기 수준) | 62.50% |
| Ep 3 Train / Val 정확도 | 80.00% / 57.81% | 86.25% / 64.69% |

사전 학습 백본은 **Ep 1부터 62.5%**로 출발한다. 사전 학습에서 배운 표현 덕분에 감정 신호를 훨씬 빨리 잡는다.

### 10-E. 실험 종합

| 백본 | 크기 | 사전 학습 | 글자당 사전 학습 Val loss | test 3,000개 |
|---|---|---|---|---|
| 무작위 | Light | 없음 | — | 62.20% |
| 무작위 | Basic | 없음 | — | 62.13% |
| Light 5 epoch | Light | 10만 자 × 5 | 4.69 | 63.03% |
| Light 20 epoch | Light | 10만 자 × 20 | 4.05 | 62.50% |
| **Basic 10 epoch** | Basic | 150만 자 × 10 | **3.24** | **65.97%** |

1. **파인튜닝만으로 약 62%가 나온다.** 모델 크기와 상관없다. (B, B-2)
2. **작은 사전 학습(Light 10만 자)은 효과가 없었다.** epoch을 4배로 늘려도 마찬가지였다. (A, B)
3. **충분한 데이터로 사전 학습하자(Basic 150만 자) 처음으로 효과가 나타났다: +3.8%p.** 모델 크기 효과가 아니라 사전 학습 효과다. (C, B-2)
4. **사전 학습 loss가 좋아지는 것과 분류가 좋아지는 것은 별개다.** Light 20 epoch은 언어 모델로서 확실히 좋아졌지만(4.69 → 4.05) 분류 효과는 0이었다. Basic처럼 **더 많은 데이터에서 배운 표현**이어야 분류에 도움이 됐다.
5. **비교는 큰 데이터로, 같은 기준으로.** 학습 중 출력(320개)만 봤다면 여러 번 틀린 결론을 냈을 것이다.

> "사전 학습은 효과가 있다. 단, 충분히 많은 데이터로 했을 때." 실제 LLM이 수십억~수조 token으로 사전 학습하는 이유를 작은 규모에서 직접 확인했다.

### 더 해 볼 수 있는 것
- Basic 파인튜닝을 2 epoch으로 줄여 보기 (Ep 3에서 val loss가 올랐으므로)
- 파인튜닝 데이터를 4,000개보다 늘려 보기 (모든 실험에서 과적합이 먼저 왔으므로)
- temperature / top-k로 Basic 생성 문장의 반복 줄이기 (노트북 마지막 셀)

### 파인튜닝 모델 저장하기
```python
save_checkpoint(light_clf, None, 'data/light_clf.pth')

# 불러올 때: 출력층이 2개인 모양으로 먼저 바꾼 뒤 load
clf = prepare_for_classification(GPTModel(LIGHT_CONFIG), num_classes=2).to(DEVICE)
load_checkpoint(clf, None, 'data/light_clf.pth', DEVICE)
```

---

## 11. 스스로 답해 보기

**Day 7**
1. final_norm 출력과 logits는 각각 무엇을 표현하는가?
2. position index가 input과 같은 device에 있어야 하는 이유는?
3. 학습 전 loss가 ln(vocab_size) 근처인 이유는?
4. tiny-batch overfit이 확인하는 것과 확인하지 못하는 것은?

**이번 실습에서 생긴 질문**
5. 사전 학습 데이터와 파인튜닝 데이터는 무엇이 다른가? (힌트: 레이블)
6. 백본이 약하면 왜 파인튜닝으로 보완하기 어려운가? (힌트: 동결)
7. 맨 끝 위치 `[:, -1, :]` 대신 마지막 non-pad 위치를 써야 하는 이유는?
8. epoch을 늘리는 것과 데이터를 늘리는 것은 어떻게 다른가?
9. 어휘 크기가 다른 두 모델의 token당 loss를 직접 비교하면 안 되는 이유는?
10. 정확도는 올랐는데 loss는 그대로일 수 있는 이유는?
11. val loss가 멈췄을 때, 과적합인지 과소적합인지 어떻게 구분하는가?
12. train과 val의 간격이 벌어지는 것만으로 과적합이라고 할 수 없는 이유는?
13. val loss가 0.01 오른 것을 과적합 신호로 보지 않는 이유는?
14. 사전 학습 val loss가 크게 좋아졌는데 분류 정확도는 그대로일 수 있는 이유는?
15. 학습 중 출력되는 정확도로 두 모델을 비교하면 안 되는 이유는? 그러면 어떻게 비교해야 하는가?
16. 사전 학습을 안 한 무작위 백본도 62%를 맞힐 수 있는 이유는?
17. Light와 Basic의 분류 차이가 사전 학습 덕분인지 어떻게 확인했는가? (힌트: B-2)
18. 같은 val loss 감소를 얻을 때, epoch을 늘리는 것과 데이터를 늘리는 것의 과적합 양상은 어떻게 달랐는가?
