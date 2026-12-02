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

설명:
- (Day 1) Transformer Explainer
    - "My cat looks at me like I am a" 입력 시 다음 token 후보와 확률을 관찰. 
    - temperature를 낮추면 1등 후보에 확률이 몰리고, 높이면 여러 후보로 퍼짐. top-k는 후보 수를 k로 제한함.

---

## 2. 핵심 구현

판단한 지점과 틀리기 쉬운 부분을 씁니다.

### 2.1 BPE (`get_pair_counts`, `merge_pair`, `train`)

- **vocabulary의 구조**: vocabulary 본체는 `id_to_token`(ID → bytes)임. 0~3은 특수 token, 4~259는 byte token(256개, 코퍼스와 무관하게 고정), 260부터는 학습으로 추가되는 merge token. `token_to_id`는 반대 방향 사전이고, `merges`는 합친 순서를 기록한 리스트.
- **겹치는 병합 (`merge_pair`)**: `zip`으로 한 칸씩 보는 `get_pair_counts`와 달리, 매칭되면 2칸, 아니면 1칸 이동해야 해서 인덱스를 직접 움직이는 `while`로 구현함. `[5,5,5]`, `(5,5)` → `[99, 5]`. `i+1 < len(ids)`를 `and` 앞에 두어 마지막 원소에서 범위를 벗어나지 않게 함.
- **동률 처리**: `max(counts, key=lambda p: (counts[p], -p[0], -p[1]))`. 튜플은 앞에서부터 비교되므로 빈도가 우선이고, 부호를 뒤집어서 빈도가 같으면 ID가 작은 쌍이 선택됨. 이 규칙이 같아야 제공된 vocab json과 결과가 일치함.
- **멈춤 조건**: (1) vocab이 `vocab_size`에 도달, (2) 쌍이 없음(`max({})`가 에러를 내므로 `max`보다 먼저 확인), (3) 최대 빈도가 2 미만.
- **새 ID와 새 token**: 새 ID는 `self.vocab_size`(목표 크기)가 아니라 `len(self.id_to_token)`(현재 크기). 새 token은 ID끼리 더하는 게 아니라 `id_to_token`에서 bytes를 꺼내 이어 붙임. 이미 합친 token끼리 다시 합쳐지므로(`(260, 261)` → `b'aaab'`) 반드시 `id_to_token`에서 찾아야 함.
- **byte-level이라 생기는 점**: BPE는 글자 경계를 모르므로 한글(3 byte)의 일부만 묶인 token이 생길 수 있음(NSMC smoke vocab에서 264 = `'한'`의 앞 2 byte). 그래도 `decode`는 bytes를 전부 이어 붙인 뒤 UTF-8로 한 번에 해석하므로 원문이 복원됨.
- **encode vs train**: `encode`는 입력 문장에서 쌍을 새로 찾지 않고, 학습 코퍼스로 만든 `merges`를 순서대로 다시 적용함. 그래서 `encode('한글')`에서 `'한'`은 296 하나로 합쳐지고 `'글'`은 byte 3개로 남음.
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
| `merge_pair`가 일부 쌍을 병합하지 않음 (에러 없음, docstring 예시 3개는 통과) | `merge_pair([3,1,2], (1,2), 99)` | 결과 `[3, 1, 2]`, 기대 `[3, 99]`. 모든 위치의 쌍을 검사해야 한다는 조건이 깨짐 | 매칭이 안 될 때도 2칸씩 이동해서 짝수 위치에서 시작하는 쌍만 검사됨 | 매칭 안 되면 `ids[i]`만 추가하고 1칸 이동하도록 수정. `[3,1,2]`, `[]`, `[1]`, docstring 예시 모두 통과, 입력 리스트가 바뀌지 않는 것도 확인 |
| (실행 전 발견) 새 token ID가 잘못 계산됨 | `train` 코드 리뷰 | 새 ID가 260, 261, ...이 아니라 모두 3000 | `self.vocab_size`(목표 크기)를 현재 크기로 착각함 | `len(self.id_to_token)`으로 수정. `'aaabdaaabac'` 학습 결과 260, 261, 262 순서로 생성됨 |
| (실행 전 발견) 새 token이 bytes가 아니라 정수 | `best = (101, 101)` | `id_to_token[260] = 202` | `best`는 ID 쌍인데 그대로 더함 | `id_to_token[best[0]] + id_to_token[best[1]]`로 수정. 260 = `b'aa'`, 262 = `b'aaab'` 확인 |

---

## 6. 참고와 AI 사용

AI 사용 자체는 감점 사유가 아닙니다. 사용 사실과 검증 과정을 기록합니다.

| 출처 (교재 / HINTS.md 단계 / 동료 / AI) | 질문·참고 내용 | 먼저 시도한 것 | 직접 검증한 방법 |
|---|---|---|---|
| HINTS.md (단계: ____) | | | |
| AI (Claude Code) | `merge_pair`와 `get_pair_counts`의 차이, 구현 방향 | 직접 `while`로 구현 | 직접 짠 코드를 리뷰받고 `[3,1,2]` 반례로 버그 확인, 수정 후 엣지 케이스 재실행 |
| AI (Claude Code) | `train` 단계별 피드백 (`max`의 key, 새 ID, bytes 이어 붙이기) | 단계별로 직접 작성 | `'aaabdaaabac'`로 학습해 merges·`encode`·`decode` 결과 확인 |
| AI (Claude Code) | `bytes` 타입(`b'...'`), byte token과 merge token, 한글 decode 복원 원리 | 노트북에서 직접 출력해 봄 | NSMC smoke vocab에서 296 = (264, 160) = `'한'` 추적, 개념 질문 1~3에 직접 답함 |

---

## 7. 회고

- 이해한 개념
    - GPT는 문장을 써 나가는 디코더 방식이라 앞부분만 보고 다음 token을 생성한다. 인코더 기반인 BERT는 문장 전체를 보고 빈칸 단어를 맞힌다. 
- 남은 질문:
- 다시 구현할 때 확인할 것:
