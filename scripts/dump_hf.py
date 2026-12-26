"""Save what the real model computes at every step, to check the engine against.

usage: python3 scripts/dump_hf.py

Writes dumps/<prompt>/*.npy. Every array has one row per token, except tokens.npy.
Runs in fp32 on the CPU, so it's slow but as exact as it gets.
Needs access to meta-llama/Llama-3.2-1B and HF_TOKEN set.
"""
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.llama import modeling_llama

MODEL = "meta-llama/Llama-3.2-1B"
OUT = Path("dumps")
PROMPTS = {
    "france": "The capital of France is",
    "story": "Once upon a time, in a small village by the sea,",
    "code": "def fibonacci(n):\n    if n < 2:\n        return n\n    return",
}


def dump(model, input_ids, folder):
    """Run one prompt and save every step. Returns the saved arrays."""
    saved = {}

    def keep(name):
        def hook(module, args, output):
            if isinstance(output, tuple):
                output = output[0]
            saved[name] = output[0].float().numpy().copy()  # [0] drops the batch
        return hook

    # Layer 0 in detail, then only the output of every layer.
    first = model.model.layers[0]
    steps = {
        "embed": model.model.embed_tokens,
        "layer00_attn_norm": first.input_layernorm,
        "layer00_q": first.self_attn.q_proj,
        "layer00_k": first.self_attn.k_proj,
        "layer00_v": first.self_attn.v_proj,
        "layer00_attn_out": first.self_attn.o_proj,
        "layer00_mlp_norm": first.post_attention_layernorm,
        "layer00_mlp_out": first.mlp,
        "final_norm": model.model.norm,
        "logits": model.lm_head,
    }
    for i, layer in enumerate(model.model.layers):
        steps[f"layer{i:02d}_out"] = layer
    hooks = [module.register_forward_hook(keep(name)) for name, module in steps.items()]

    # RoPE is a plain function, not a module, so wrap it and keep its first call.
    original_rope = modeling_llama.apply_rotary_pos_emb

    def rope(q, k, *args, **kwargs):
        q_out, k_out = original_rope(q, k, *args, **kwargs)
        if "layer00_q_rope" not in saved:
            for name, t in (("layer00_q_rope", q_out), ("layer00_k_rope", k_out)):
                # (heads, tokens, head_dim) -> (tokens, heads * head_dim), same as q and k
                saved[name] = t[0].transpose(0, 1).flatten(1).float().numpy().copy()
        return q_out, k_out

    modeling_llama.apply_rotary_pos_emb = rope
    try:
        with torch.no_grad():
            model(input_ids, use_cache=False)
    finally:
        modeling_llama.apply_rotary_pos_emb = original_rope
        for h in hooks:
            h.remove()

    # The saved pieces have to add up, or something was saved from the wrong place.
    total = saved["embed"] + saved["layer00_attn_out"] + saved["layer00_mlp_out"]
    assert np.allclose(total, saved["layer00_out"], atol=1e-4), "layer 0 doesn't add up"

    saved["tokens"] = input_ids[0].numpy().astype(np.int32)
    folder.mkdir(parents=True, exist_ok=True)
    for name, array in saved.items():
        np.save(folder / f"{name}.npy", array)
    return saved


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, attn_implementation="eager")
    model = model.float().eval()

    for name, prompt in PROMPTS.items():
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids
        saved = dump(model, input_ids, OUT / name)
        best = tokenizer.decode([int(saved["logits"][-1].argmax())])
        print(f"{name}: {len(saved['tokens'])} tokens, next token is {best!r}")

    print()
    for array_name in sorted(saved):
        print(f"{array_name:20} {saved[array_name].shape}")


if __name__ == "__main__":
    main()
