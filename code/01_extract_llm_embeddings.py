#!/usr/bin/env python3
"""
01_extract_llm_embeddings.py
============================
Full-reproducibility script (GPU required) to extract layer-wise sentence
representations from the five open-weight LLMs evaluated in this study.

All models are presented with the 128 Traditional Chinese stimulus sentences
as raw text (without task instructions, chat templates, prompts, or visual
inputs). For Qwen2.5-VL-3B-Instruct, only text tokens are supplied and hidden
states are extracted from the 36 transformer layers of its language model
(no vision-encoder outputs are used). The input embedding layer (index 0) is
excluded; all retained transformer layers (292 total across 5 models) are
aggregated via attention-mask-weighted mean pooling across non-padding tokens
(max_length = 50, truncation = True, padding = True).

Usage (from repository root):
    python code/01_extract_llm_embeddings.py --model Llama-3.1-8B --out-dir embeddings_cache
    python code/01_extract_llm_embeddings.py --all --out-dir embeddings_cache
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_SPECS = {
    "Llama-3.1-8B": {
        "hf_id": "meta-llama/Llama-3.1-8B",
        "n_layers": 32,
        "is_vl": False,
    },
    "Llama-3.3-70B-Instruct": {
        "hf_id": "meta-llama/Llama-3.3-70B-Instruct",
        "n_layers": 80,
        "is_vl": False,
    },
    "FoxBrain-70B": {
        "hf_id": "FoxconnAI/Llama3.1-FoxBrain-70B",
        "n_layers": 80,
        "is_vl": False,
    },
    "Qwen2.5-VL-3B-Instruct": {
        "hf_id": "Qwen/Qwen2.5-VL-3B-Instruct",
        "n_layers": 36,
        "is_vl": True,
    },
    "Qwen3-32B": {
        "hf_id": "Qwen/Qwen3-32B",
        "n_layers": 64,
        "is_vl": False,
    },
}


def extract_model_embeddings(model_name: str, stimuli_df: pd.DataFrame, out_dir: Path,
                             batch_size: int = 16, max_length: int = 50, dtype: str = "bfloat16"):
    spec = MODEL_SPECS[model_name]
    hf_id = spec["hf_id"]
    torch_dtype = getattr(torch, dtype)
    model_out = out_dir / model_name
    model_out.mkdir(parents=True, exist_ok=True)

    print(f"[Extract] Loading tokenizer & model: {model_name} ({hf_id})")
    tokenizer = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if spec["is_vl"]:
        from transformers import Qwen2_5_VLForConditionalGeneration
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            hf_id, torch_dtype=torch_dtype, device_map="auto", trust_remote_code=True
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            hf_id, torch_dtype=torch_dtype, device_map="auto", trust_remote_code=True
        )
    model.eval()

    sentences = stimuli_df["items"].astype(str).tolist()
    item_ids = stimuli_df["item_id"].tolist()
    n_layers = spec["n_layers"]
    layer_buffers = {l: [] for l in range(1, n_layers + 1)}

    with torch.no_grad():
        for start in range(0, len(sentences), batch_size):
            batch_texts = sentences[start : start + batch_size]
            enc = tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            )
            device = next(model.parameters()).device
            enc = {k: v.to(device) for k, v in enc.items()}
            outputs = model(**enc, output_hidden_states=True, use_cache=False)

            hidden_states = outputs.hidden_states[1:]
            assert len(hidden_states) == n_layers, f"Expected {n_layers} layers, got {len(hidden_states)}"

            mask = enc["attention_mask"].unsqueeze(-1).float()
            mask_sum = mask.sum(dim=1).clamp(min=1.0)

            for layer_idx, hs in enumerate(hidden_states, start=1):
                pooled = (hs.float() * mask).sum(dim=1) / mask_sum
                layer_buffers[layer_idx].append(pooled.cpu().numpy())

    for layer_idx in range(1, n_layers + 1):
        arr = np.vstack(layer_buffers[layer_idx])
        np.savez_compressed(
            model_out / f"layer_{layer_idx:02d}.npz",
            item_id=np.array(item_ids),
            items=np.array(sentences),
            embeddings=arr.astype(np.float32),
        )
    print(f"[Extract] Saved {n_layers} layers ({arr.shape}) to {model_out}")


def main():
    parser = argparse.ArgumentParser(description="Extract layer-wise LLM sentence embeddings.")
    parser.add_argument("--stimuli", type=Path, default=Path("data/stimuli_metadata_128items.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("embeddings_cache"))
    parser.add_argument("--model", type=str, choices=list(MODEL_SPECS.keys()), default=None)
    parser.add_argument("--all", action="store_true", help="Extract all 5 models sequentially.")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=50)
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["float16", "bfloat16", "float32"])
    args = parser.parse_args()

    stimuli_df = pd.read_csv(args.stimuli)
    models = list(MODEL_SPECS.keys()) if args.all else ([args.model] if args.model else ["Llama-3.1-8B"])
    for m in models:
        extract_model_embeddings(m, stimuli_df, args.out_dir, args.batch_size, args.max_length, args.dtype)


if __name__ == "__main__":
    main()
