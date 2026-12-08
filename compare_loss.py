"""
Smoke / Light / Basic을 같은 에포크로 학습하고, 세 모델의 loss 변화를 한 그래프에 그리는 스크립트.

사용법 (프로젝트 루트에서):
    python compare_loss.py                              # 세 모델 5 에포크 학습 → 그래프
    python compare_loss.py --epochs 10                  # 10 에포크
    python compare_loss.py --scale smoke light          # 일부만 (기록은 기존 것과 합쳐짐)
    python compare_loss.py --plot-only                  # 학습 없이 저장된 기록으로 다시 그리기
    python compare_loss.py --plot-only --x tokens --y char
    python compare_loss.py --plot-only --epochs 10 --max-epoch 6     # 10 에포크 기록 중 6 에포크까지만
    python compare_loss.py --plot-only --epochs 10 --scale light basic --y char --values  # 두 모델 loss 값 표시
    python compare_loss.py --plot-only --epochs 10 --scale light basic --rate --y char   # 변화율만 따로

그래프 옵션:
    --x epoch   (기본) 에포크. 세 모델의 학습량을 같은 기준으로 비교
    --x tokens  지금까지 본 토큰 수 (로그 스케일)
    --x step    가중치 업데이트 횟수
    --y token   (기본) 토큰당 loss. 회색 점선 = ln(어휘 수), 학습 전 기대값
    --y char    글자당 loss = 토큰당 loss ÷ 토큰당 글자 수. 어휘 크기가 달라도 공정하게 비교
    --rate      loss 대신 "에포크당 loss 감소량"을 그림 (클수록 빨리 좋아지는 중, 0 근처면 정체, 음수면 악화)
    --scale     --plot-only일 때도 지정한 규모만 그림 (예: --scale light basic)

저장되는 파일:
    data/loss_compare_e{에포크}.json     규모별 loss 기록 (다시 그릴 때 사용)
    data/loss_compare_e{에포크}_{x}_{y}.png
    data/{scale}_ckpt_e{에포크}.pth      규모별 체크포인트 (try_model.py --ckpt로 생성해 볼 수 있음)
"""
import argparse
import json
import logging
import math
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt

from try_model import SCALES, Skip, load_tokenizer, train
from src.model import GPTModel
from src.utils import set_seed, get_device

COLORS = {"smoke": "#f47230", "light": "#00b894", "basic": "#257de0"}

# 한글 폰트 (macOS / Windows / Linux 순서로 있는 것을 사용)
matplotlib.rcParams["font.family"] = ["AppleGothic", "Malgun Gothic", "NanumGothic", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)   # 없는 폰트 경고 숨김


def run(scales, epochs, eval_freq, prompt, log_path):
    logs = json.loads(log_path.read_text()) if log_path.exists() else {}
    device = get_device()
    for scale in scales:
        print(f"\n{'=' * 30} {scale} ({epochs} epochs) {'=' * 30}")
        s = SCALES[scale]
        try:
            tok = load_tokenizer(scale, s, allow_train=True)
            set_seed(42)
            model = GPTModel(s["config"]).to(device)
            logs[scale] = train(model, tok, s, epochs, f"data/{scale}_ckpt_e{epochs}.pth",
                                prompt, device, eval_freq=eval_freq)
        except Skip as e:
            print(f"[{scale}] 건너뜀: {e}")
            continue
        log_path.write_text(json.dumps(logs, indent=1))     # 규모 하나 끝날 때마다 저장
    return logs


def plot(logs, x, y, out, max_epoch=None, values=False):
    fig, ax = plt.subplots(figsize=(8, 5))
    for scale in SCALES:                                       # 항상 smoke → light → basic 순서
        if scale not in logs:
            continue
        h = logs[scale]
        seen = h["tokens_seen"]
        if max_epoch is not None:                              # 앞 N 에포크까지만 (시드가 같아 N 에포크 학습과 같은 곡선)
            keep = [i for i, t in enumerate(seen) if t / h["tokens_per_epoch"] <= max_epoch]
            h = {**h, **{k: [h[k][i] for i in keep] for k in ("tokens_seen", "train_losses", "val_losses")}}
            seen = h["tokens_seen"]
        xs = {"epoch": [t / h["tokens_per_epoch"] for t in seen],
              "tokens": seen,
              "step": [t / h["tokens_per_step"] - 1 for t in seen]}[x]   # step 0에서 1배치를 이미 봄
        div = h["chars_per_token"] if y == "char" else 1.0
        c = COLORS[scale]
        ax.plot(xs, [v / div for v in h["train_losses"]], color=c, lw=2, marker="o", ms=3,
                label=f"{scale} train")
        ax.plot(xs, [v / div for v in h["val_losses"]], color=c, lw=2, ls="--", marker="D", ms=3,
                label=f"{scale} val")
        if y == "token":
            ax.axhline(math.log(h["vocab_size"]), color=c, lw=1, ls=":", alpha=0.6)
        if values:                                             # val 값을 점 옆에 표시하고 표로 출력
            ep = [t / h["tokens_per_epoch"] for t in seen]
            for xv, v in zip(xs, h["val_losses"]):
                ax.annotate(f"{v / div:.2f}", (xv, v / div), textcoords="offset points", xytext=(0, 6),
                            ha="center", fontsize=7, color=c)
            print(f"\n[{scale}] {'에포크':>6} {'train':>7} {'val':>7}")
            for e, tr, va in zip(ep, h["train_losses"], h["val_losses"]):
                print(f"{'':>8}{e:>6.2f} {tr / div:>7.3f} {va / div:>7.3f}")
        print(f"[{scale}] 마지막 기록 train {h['train_losses'][-1] / div:.3f} | val {h['val_losses'][-1] / div:.3f}"
              + (f" | 학습 {h['train_sec']:.0f}초 (전체 {h['epochs']} 에포크)")
              + f" | 토큰당 {h['chars_per_token']:.2f}글자")

    ax.set_xlabel({"epoch": "에포크", "tokens": "본 토큰 수", "step": "step"}[x])
    ax.set_ylabel("글자당 loss (토큰당 loss ÷ 토큰당 글자 수)" if y == "char"
                  else "토큰당 loss (점선 = ln 어휘 수)")
    if x == "tokens":
        ax.set_xscale("log")
    epochs = max_epoch if max_epoch is not None else next(iter(logs.values()))["epochs"]
    names = " / ".join(k.capitalize() for k in SCALES if k in logs)
    ax.set_title(f"{names} loss 비교 ({epochs:g} epochs)")
    ax.grid(alpha=0.3)
    ax.legend(ncol=3, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"그래프 저장: {out}")
    plt.show()


def epochs_of(h):
    return [t / h["tokens_per_epoch"] for t in h["tokens_seen"]]


def plot_rate(logs, y, out, max_epoch=None):
    """에포크당 loss 감소량 = -(다음 기록 loss - 이전 기록 loss) ÷ (두 기록 사이 에포크). 두 기록의 가운데에 찍음."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for scale in SCALES:
        if scale not in logs:
            continue
        h = logs[scale]
        ep = epochs_of(h)
        div = h["chars_per_token"] if y == "char" else 1.0
        keep = [i for i, e in enumerate(ep) if max_epoch is None or e <= max_epoch]
        c = COLORS[scale]
        for key, ls, mk, name in [("train_losses", "-", "o", "train"), ("val_losses", "--", "D", "val")]:
            v = [h[key][i] / div for i in keep]
            e = [ep[i] for i in keep]
            mid = [(e[i] + e[i - 1]) / 2 for i in range(1, len(e))]
            rate = [-(v[i] - v[i - 1]) / (e[i] - e[i - 1]) for i in range(1, len(e))]
            ax.plot(mid, rate, color=c, lw=2, ls=ls, marker=mk, ms=3, label=f"{scale} {name}")
            if name == "val":
                print(f"[{scale}] val 에포크당 감소량: " + ", ".join(
                    f"{m:.1f}ep {r:+.3f}" for m, r in zip(mid, rate)))
    ax.axhline(0, color="#888780", lw=1)
    ax.set_xlabel("에포크")
    unit = "글자당" if y == "char" else "토큰당"
    ax.set_ylabel(f"에포크당 {unit} loss 감소량 (0 = 정체, 음수 = 악화)")
    ax.set_title(f"loss 변화율 ({', '.join(s for s in SCALES if s in logs)})")
    ax.grid(alpha=0.3)
    ax.legend(ncol=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"그래프 저장: {out}")
    plt.show()


def main():
    ap = argparse.ArgumentParser(description="세 모델을 같은 에포크로 학습하고 loss를 한 그래프에 비교")
    ap.add_argument("--scale", nargs="+", default=list(SCALES), choices=list(SCALES))
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--eval-freq", type=int, default=None,
                    help="몇 step마다 loss를 기록할지 (기본: 규모별 config 값). 작을수록 곡선이 촘촘하지만 느려짐")
    ap.add_argument("--prompt", default="이 영화는", help="에포크마다 출력할 생성 샘플의 시작 문장")
    ap.add_argument("--plot-only", action="store_true", help="학습 없이 저장된 기록으로 그래프만")
    ap.add_argument("--x", choices=["epoch", "tokens", "step"], default="epoch")
    ap.add_argument("--y", choices=["token", "char"], default="token")
    ap.add_argument("--values", action="store_true", help="val loss 값을 점 옆에 표시하고 에포크별 표로 출력")
    ap.add_argument("--rate", action="store_true", help="loss 대신 에포크당 loss 감소량(변화율)을 그림")
    ap.add_argument("--max-epoch", type=float, default=None,
                    help="그래프에 이 에포크까지만 표시 (예: --epochs 10 --max-epoch 6)")
    args = ap.parse_args()

    log_path = Path(f"data/loss_compare_e{args.epochs}.json")
    if args.plot_only:
        if not log_path.exists():
            raise SystemExit(f"{log_path}가 없습니다. --plot-only 없이 먼저 학습하세요.")
        logs = json.loads(log_path.read_text())
    else:
        logs = run(args.scale, args.epochs, args.eval_freq, args.prompt, log_path)
    logs = {k: v for k, v in logs.items() if k in args.scale}       # --scale로 고른 규모만 그림
    if not logs:
        raise SystemExit("그릴 기록이 없습니다.")
    suffix = f"_to{args.max_epoch:g}" if args.max_epoch is not None else ""
    if args.rate:
        names = "_".join(k for k in SCALES if k in logs)
        plot_rate(logs, args.y, f"data/loss_rate_e{args.epochs}_{args.y}_{names}{suffix}.png", args.max_epoch)
        return
    plot(logs, args.x, args.y, f"data/loss_compare_e{args.epochs}_{args.x}_{args.y}{suffix}.png",
         max_epoch=args.max_epoch, values=args.values)


if __name__ == "__main__":
    main()