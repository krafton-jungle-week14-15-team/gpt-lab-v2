"""
사전 학습 체크포인트로 감성 분류기를 파인 튜닝하고, 문장을 긍정/부정으로 분류하는 스크립트.

사용법 (프로젝트 루트에서):
    python try_sentiment.py --train                    # Basic 백본으로 파인 튜닝 → 저장 → 예시 분류
    python try_sentiment.py --scale light --train      # Light 백본으로
    python try_sentiment.py "배우 연기가 최고" "시간 아깝다"   # 저장된 분류기로 문장 분류만
    python try_sentiment.py --train --n-train 8000 --epochs 3

필요한 파일:
    사전 학습: data/{scale}_ckpt.pth, 단어 사전 (노트북 학습 셀이 만듦)
    분류 데이터: data/nsmc_sentiment_{train,val}.jsonl (download_data.py가 만듦)
    분류기 저장 위치: data/{scale}_clf.pth
"""
import argparse
import os

import torch
from torch.utils.data import DataLoader

from src.configs import (LIGHT_CONFIG, LIGHT_DATA, BASIC_CONFIG, BASIC_DATA,
                         assert_vocab_match)
from src.bpe import BPETokenizer
from src.model import GPTModel
from src.train import load_checkpoint
from src.finetune import (load_sentiment_jsonl, NSMCDataset, prepare_for_classification,
                          train_classifier_simple, calc_accuracy_loader, classify_review)
from src.utils import set_seed, get_device, count_parameters

SCALES = {"light": (LIGHT_CONFIG, LIGHT_DATA), "basic": (BASIC_CONFIG, BASIC_DATA)}
EXAMPLES = ["배우들 연기가 정말 최고였다", "시간 아깝다 돈 아깝다",
            "스토리는 뻔했지만 영상미는 좋았다", "다시는 안 본다"]


def must_exist(path, hint):
    if not os.path.exists(path):
        raise SystemExit(f"{path}가 없습니다. {hint}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("texts", nargs="*", help="분류할 문장들 (없으면 예시 문장)")
    ap.add_argument("--scale", choices=SCALES, default="basic")
    ap.add_argument("--train", action="store_true", help="사전 학습 체크포인트에서 파인 튜닝부터")
    ap.add_argument("--backbone", default=None, help="사전 학습 체크포인트 (기본: data/{scale}_ckpt.pth)")
    ap.add_argument("--clf", default=None, help="분류기 체크포인트 (기본: data/{scale}_clf.pth)")
    ap.add_argument("--n-train", type=int, default=4000)
    ap.add_argument("--n-val", type=int, default=800)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=5e-4)
    args = ap.parse_args()

    config, data = SCALES[args.scale]
    backbone_path = args.backbone or f"data/{args.scale}_ckpt.pth"
    clf_path = args.clf or f"data/{args.scale}_clf.pth"
    device = get_device()
    ctx = config["context_length"]

    # 1) 사전 학습 때와 같은 토크나이저
    must_exist(data["vocab_path"], f"노트북에서 {args.scale} 사전 학습 셀을 먼저 실행하세요.")
    tok = BPETokenizer(vocab_size=data["vocab_size"]).load(data["vocab_path"])
    assert_vocab_match(config, tok)
    pad = tok.get_pad_id()

    # 2) 같은 설정으로 모델을 만들고, 분류용으로 out_head 교체 (vocab → 2)
    model = GPTModel(config)

    if args.train:
        # 사전 학습 가중치를 먼저 채운 뒤 분류 모델로 바꿈
        must_exist(backbone_path, f"노트북에서 {args.scale} 사전 학습 셀을 먼저 실행하세요.")
        load_checkpoint(model, None, backbone_path, "cpu")
        model = prepare_for_classification(model, num_classes=2).to(device)
        print(f"[{args.scale}] 백본 {backbone_path} | 학습 파라미터 {count_parameters(model):,} "
              f"/ 전체 {sum(p.numel() for p in model.parameters()):,}")

        train_rows = load_sentiment_jsonl("data/nsmc_sentiment_train.jsonl", limit=args.n_train)
        val_rows = load_sentiment_jsonl("data/nsmc_sentiment_val.jsonl", limit=args.n_val)
        tr_dl = DataLoader(NSMCDataset(train_rows, tok, max_length=ctx, pad_token_id=pad),
                           batch_size=16, shuffle=True, drop_last=True)
        va_dl = DataLoader(NSMCDataset(val_rows, tok, max_length=ctx, pad_token_id=pad),
                           batch_size=64, shuffle=False)

        set_seed(42)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)
        train_classifier_simple(model, tr_dl, va_dl, opt, device, num_epochs=args.epochs,
                                eval_freq=50, eval_iter=5, pad_token_id=pad)
        acc = calc_accuracy_loader(va_dl, model, device, pad_token_id=pad)
        print(f"검증 정확도 (전체 {len(val_rows)}개): {acc * 100:.2f}%")

        torch.save({"model_state_dict": model.state_dict()}, clf_path)
        print(f"분류기 저장: {clf_path}")
    else:
        # 저장된 분류기: 구조를 먼저 분류용으로 바꿔야 가중치 형상이 맞음
        must_exist(clf_path, "--train으로 먼저 파인 튜닝하세요.")
        model = prepare_for_classification(model, num_classes=2)
        load_checkpoint(model, None, clf_path, "cpu")
        model = model.to(device)
        print(f"[{args.scale}] 분류기 {clf_path} 불러옴")

    # 3) 문장 분류
    model.eval()
    print()
    for text in (args.texts or EXAMPLES):
        pred = classify_review(text, model, tok, device, max_length=ctx, pad_token_id=pad)
        print(f"{pred} | {text}")


if __name__ == "__main__":
    main()