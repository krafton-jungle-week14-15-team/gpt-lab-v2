"""
Smoke / Light / Basic 모델을 같은 사용법으로 실행해 비교하는 스크립트.

세 가지 모드 (프로젝트 루트에서 실행):
    1) 불러와서 생성 (기본)   data/{scale}_ckpt.pth를 불러와 텍스트 생성
    2) --random               학습 없이 랜덤 가중치로 생성 (학습 전 baseline)
    3) --train                학습 → data/{scale}_ckpt_e{에포크}.pth 저장 → 생성

사용 예:
    python try_model.py --scale light                         # Light 체크포인트로 생성
    python try_model.py --scale smoke light basic             # 세 규모를 한 번에 비교
    python try_model.py --scale all --random                  # 세 규모 모두 랜덤 가중치로
    python try_model.py --scale smoke --train                 # config 기본 에포크로 학습
    python try_model.py --scale light --train --epochs 10     # 10 에포크 학습
    python try_model.py --scale light --ckpt data/light_ckpt_e10.pth
    python try_model.py --scale basic --prompt "최악의" --prompt "배우 연기가"
    python try_model.py --scale light --temperature 1.0 --top-k 50 --max-new-tokens 60

--train의 저장 경로는 기본으로 data/{scale}_ckpt_e{에포크}.pth입니다.
노트북이 쓰는 data/{scale}_ckpt.pth를 덮어쓰지 않기 위해서입니다.

필요한 파일:
    smoke: data/nsmc_bpe_vocab_smoke.json (제공), data/smoke_ckpt.pth (노트북 Smoke 셀)
    light: data/nsmc_bpe_vocab_light.json (제공), data/light_ckpt.pth (노트북 Light 셀)
    basic: data/nsmc_bpe_vocab_basic.json, data/basic_ckpt.pth (노트북 Basic 셀)
           Basic 단어 사전이 없으면 --train 때 직접 학습해서 저장합니다.
    --train: data/nsmc_lm_train.txt, data/nsmc_lm_val.txt (download_data.py)
"""
import argparse
import os
import time
from pathlib import Path

import torch

from src.configs import (SMOKE_CONFIG, SMOKE_DATA, SMOKE_TRAIN,
                         LIGHT_CONFIG, LIGHT_DATA, LIGHT_TRAIN,
                         BASIC_CONFIG, BASIC_DATA, BASIC_TRAIN,
                         assert_vocab_match)
from src.bpe import BPETokenizer
from src.dataset import create_dataloader_v1
from src.model import GPTModel
from src.train import (train_model_simple, load_checkpoint, generate,
                       text_to_token_ids, token_ids_to_text)
from src.utils import set_seed, get_device, count_parameters

# 규모별 설정. val_div: 검증 텍스트 길이 = chars // val_div (노트북 셀과 같게, None이면 전체)
SCALES = {
    "smoke": dict(config=SMOKE_CONFIG, data=SMOKE_DATA, train=SMOKE_TRAIN, val_div=5),
    "light": dict(config=LIGHT_CONFIG, data=LIGHT_DATA, train=LIGHT_TRAIN, val_div=10),
    "basic": dict(config=BASIC_CONFIG, data=BASIC_DATA, train=BASIC_TRAIN, val_div=None),
}
TRAIN_TXT, VAL_TXT = Path("data/nsmc_lm_train.txt"), Path("data/nsmc_lm_val.txt")


class Skip(Exception):
    """이 규모는 건너뛰고 다음 규모로 (파일이 없을 때 등)."""


def load_tokenizer(scale, s, allow_train):
    data = s["data"]
    tok = BPETokenizer(vocab_size=data["vocab_size"])
    if os.path.exists(data["vocab_path"]):
        tok.load(data["vocab_path"])
    elif scale == "basic" and allow_train:
        # 노트북 Basic 셀과 같은 방식: 처음 한 번 학습해서 저장, 이후 재사용
        t0 = time.time()
        corpus = TRAIN_TXT.read_text(encoding="utf-8")
        tok.train(corpus[:data["chars"]]).save(data["vocab_path"])
        print(f"BPE 학습 {time.time() - t0:.0f}초 → {data['vocab_path']}")
    else:
        raise Skip(f"{data['vocab_path']}가 없습니다. 노트북 {scale} 셀을 실행하거나 --train으로 학습하세요.")
    assert_vocab_match(s["config"], tok)
    return tok


def train(model, tok, s, epochs, ckpt, prompt, device, eval_freq=None):
    """학습하고 기록을 돌려줍니다. compare_loss.py도 이 함수를 씁니다."""
    if not TRAIN_TXT.exists():
        raise Skip(f"{TRAIN_TXT}가 없습니다. python download_data.py를 먼저 실행하세요.")
    cfg, data, hp = s["config"], s["data"], s["train"]
    ctx = cfg["context_length"]
    corpus = TRAIN_TXT.read_text(encoding="utf-8")
    val_corpus = VAL_TXT.read_text(encoding="utf-8")
    if s["val_div"]:
        val_corpus = val_corpus[:data["chars"] // s["val_div"]]

    tr = create_dataloader_v1(corpus[:data["chars"]], tok, batch_size=hp["batch_size"],
                              max_length=ctx, stride=ctx, drop_last=True, shuffle=True)
    va = create_dataloader_v1(val_corpus, tok, batch_size=hp["batch_size"],
                              max_length=ctx, stride=ctx, drop_last=False, shuffle=False)
    print(f"train {len(tr.dataset):,}개 / val {len(va.dataset):,}개 sample "
          f"| {len(tr)} steps/epoch | {epochs} epochs")

    opt = torch.optim.AdamW(model.parameters(), lr=hp["learning_rate"],
                            weight_decay=hp["weight_decay"])
    t0 = time.time()
    train_losses, val_losses, tokens_seen = train_model_simple(
        model, tr, va, opt, device,
        num_epochs=epochs,                               # config를 바꾸지 않고 여기서 조절
        eval_freq=eval_freq or hp["eval_freq"], eval_iter=hp["eval_iter"],
        start_context=prompt, tokenizer=tok,
        grad_clip=hp["grad_clip"], ckpt_path=ckpt)
    sec = time.time() - t0
    print(f"학습 {sec:.0f}초 | 저장: {ckpt}")

    n_tokens = len(tr.dataset) * ctx                     # 학습 토큰 수 (sample × context)
    return dict(train_losses=train_losses, val_losses=val_losses, tokens_seen=tokens_seen,
                epochs=epochs, train_sec=sec,
                tokens_per_step=hp["batch_size"] * ctx,
                tokens_per_epoch=len(tr) * hp["batch_size"] * ctx,
                chars_per_token=len(corpus[:data["chars"]]) / n_tokens,  # Basic은 전체가 150만 자보다 짧음
                vocab_size=cfg["vocab_size"])


def run_scale(scale, args, device):
    s = SCALES[scale]
    cfg = s["config"]
    prompts = args.prompt or ["이 영화는", "최악의", "배우들의 연기가"]

    # 1) 학습 때와 같은 토크나이저
    tok = load_tokenizer(scale, s, allow_train=args.train)

    # 2) 같은 설정으로 빈 모델을 만들고 → 랜덤 / 학습 / 체크포인트 중 하나
    set_seed(42)
    model = GPTModel(cfg).to(device)
    if args.random:
        source = "랜덤 가중치 (학습 안 함)"
    elif args.train:
        epochs = args.epochs or s["train"]["num_epochs"]
        ckpt = args.ckpt or f"data/{scale}_ckpt_e{epochs}.pth"
        train(model, tok, s, epochs, ckpt, prompts[0], device)
        source = ckpt
    else:
        ckpt = args.ckpt or f"data/{scale}_ckpt.pth"
        if not os.path.exists(ckpt):
            raise Skip(f"{ckpt}가 없습니다. 노트북 {scale} 셀을 실행하거나 --train으로 먼저 학습하세요.")
        load_checkpoint(model, None, ckpt, device)
        source = ckpt

    print(f"[{scale}] {source} | device {device} | ctx {cfg['context_length']} "
          f"| vocab {cfg['vocab_size']} | 파라미터 {count_parameters(model):,}")

    # 3) 프롬프트마다 greedy와 샘플링 비교
    model.eval()                                       # 드롭아웃 끄기
    for prompt in prompts:
        idx = text_to_token_ids(prompt, tok).to(device)
        print(f"\n=== 프롬프트: {prompt!r}  (토큰 {idx.shape[1]}개)")
        for name, kw in [("greedy", dict(temperature=0.0)),
                         (f"T={args.temperature} top-k={args.top_k}",
                          dict(temperature=args.temperature, top_k=args.top_k))]:
            set_seed(args.seed)
            with torch.no_grad():
                out = generate(model, idx, args.max_new_tokens, cfg["context_length"], **kw)
            print(f"[{name}] {tuple(idx.shape)} -> {tuple(out.shape)}")
            print(f"  {token_ids_to_text(out.cpu(), tok)!r}")


def main():
    ap = argparse.ArgumentParser(description="Smoke/Light/Basic 모델 학습·생성 비교")
    ap.add_argument("--scale", nargs="+", default=["light"], choices=[*SCALES, "all"],
                    help="실행할 규모, 여러 개 지정 가능 (all = 셋 다)")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--train", action="store_true", help="학습부터 실행")
    mode.add_argument("--random", action="store_true", help="학습 없이 랜덤 가중치로 생성")
    ap.add_argument("--epochs", type=int, default=None, help="--train 에포크 수 (기본: 규모별 config 값)")
    ap.add_argument("--ckpt", default=None, help="체크포인트 경로 (규모를 하나만 지정할 때)")
    ap.add_argument("--prompt", action="append", help="시작 문장, 여러 번 지정 가능")
    ap.add_argument("--max-new-tokens", type=int, default=40)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0, help="샘플링 시드")
    args = ap.parse_args()

    scales = list(SCALES) if "all" in args.scale else list(dict.fromkeys(args.scale))
    if args.ckpt and len(scales) > 1:
        ap.error("--ckpt는 --scale을 하나만 지정할 때 쓸 수 있습니다.")

    device = get_device()
    for i, scale in enumerate(scales):
        if i:
            print("\n" + "=" * 70 + "\n")
        try:
            run_scale(scale, args, device)
        except Skip as e:
            if len(scales) == 1:
                raise SystemExit(str(e))
            print(f"[{scale}] 건너뜀: {e}")


if __name__ == "__main__":
    main()