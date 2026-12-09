"""Offline greedy decoding from the shallow model's saved result.pt."""
import argparse
from pathlib import Path
import torch
from transformers import AutoTokenizer
from model import Config, ShallowLM

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=32)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir / "tokenizer", local_files_only=True)
    model = ShallowLM(Config())
    model.load_state_dict(torch.load(args.model_dir / "result.pt", map_location="cpu", weights_only=True))
    model.to(device).eval()
    ids = tokenizer(args.prompt, return_tensors="pt").input_ids.to(device)
    if not ids.size(1):
        ids = torch.tensor([[tokenizer.eos_token_id]], device=device)
    with torch.inference_mode():
        for _ in range(args.max_new_tokens):
            token = model(ids[:, -2048:])[:, -1].argmax(-1, keepdim=True)
            ids = torch.cat((ids, token), dim=1)
            if token.item() == tokenizer.eos_token_id:
                break
    print(tokenizer.decode(ids[0].tolist(), skip_special_tokens=True))

if __name__ == "__main__":
    main()
