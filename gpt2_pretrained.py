"""교재 5.5: OpenAI GPT-2(124M) 가중치를 우리 GPTModel에 로드하고 생성해 보기"""
import sys
sys.path.insert(0, "src")          # src/의 model.py, train.py를 import하기 위해

import numpy as np
import torch
import tiktoken

from model import GPTModel
from train import generate
from gpt_download import download_and_load_gpt2

# 1. 가중치 로드 (이미 받았으면 다운로드는 건너뜀)
settings, params = download_and_load_gpt2(model_size="124M", models_dir="gpt2")

# 2. GPT-2 124M과 똑같은 설정
GPT2_CONFIG = {
    "vocab_size": 50257,
    "context_length": 1024,
    "emb_dim": 768,
    "n_heads": 12,
    "n_layers": 12,
    "drop_rate": 0.0,
    "qkv_bias": True,
}

# 3. 가중치를 각 층에 넣기
def assign(left, right):
    if left.shape != right.shape:
        raise ValueError(f"Shape mismatch. Left: {left.shape}, Right: {right.shape}")
    return torch.nn.Parameter(torch.tensor(right))

def load_weights_into_gpt(gpt, params):
    gpt.pos_emb.weight = assign(gpt.pos_emb.weight, params["wpe"])
    gpt.tok_emb.weight = assign(gpt.tok_emb.weight, params["wte"])

    for b in range(len(params["blocks"])):
        blk = params["blocks"][b]
        att = gpt.trf_blocks[b].att

        q_w, k_w, v_w = np.split(blk["attn"]["c_attn"]["w"], 3, axis=-1)
        att.W_query.weight = assign(att.W_query.weight, q_w.T)
        att.W_key.weight   = assign(att.W_key.weight,   k_w.T)
        att.W_value.weight = assign(att.W_value.weight, v_w.T)

        q_b, k_b, v_b = np.split(blk["attn"]["c_attn"]["b"], 3, axis=-1)
        att.W_query.bias = assign(att.W_query.bias, q_b)
        att.W_key.bias   = assign(att.W_key.bias,   k_b)
        att.W_value.bias = assign(att.W_value.bias, v_b)

        att.out_proj.weight = assign(att.out_proj.weight, blk["attn"]["c_proj"]["w"].T)
        att.out_proj.bias   = assign(att.out_proj.bias,   blk["attn"]["c_proj"]["b"])

        ff = gpt.trf_blocks[b].ff
        ff.layers[0].weight = assign(ff.layers[0].weight, blk["mlp"]["c_fc"]["w"].T)
        ff.layers[0].bias   = assign(ff.layers[0].bias,   blk["mlp"]["c_fc"]["b"])
        ff.layers[2].weight = assign(ff.layers[2].weight, blk["mlp"]["c_proj"]["w"].T)
        ff.layers[2].bias   = assign(ff.layers[2].bias,   blk["mlp"]["c_proj"]["b"])

        n1, n2 = gpt.trf_blocks[b].norm1, gpt.trf_blocks[b].norm2
        n1.scale = assign(n1.scale, blk["ln_1"]["g"]); n1.shift = assign(n1.shift, blk["ln_1"]["b"])
        n2.scale = assign(n2.scale, blk["ln_2"]["g"]); n2.shift = assign(n2.shift, blk["ln_2"]["b"])

    gpt.final_norm.scale = assign(gpt.final_norm.scale, params["g"])
    gpt.final_norm.shift = assign(gpt.final_norm.shift, params["b"])
    gpt.out_head.weight  = assign(gpt.out_head.weight,  params["wte"])

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
gpt = GPTModel(GPT2_CONFIG)
load_weights_into_gpt(gpt, params)
gpt.to(device)
gpt.eval()

# 4. 생성 (GPT-2 전용 토크나이저 + 영어 프롬프트)
tokenizer = tiktoken.get_encoding("gpt2")
prompt = "hello world"
idx = torch.tensor([tokenizer.encode(prompt)], device=device)

torch.manual_seed(123)
out = generate(gpt, idx, max_new_tokens=5,
               context_size=GPT2_CONFIG["context_length"],
               temperature=1.5, top_k=50)
print(tokenizer.decode(out[0].tolist()))