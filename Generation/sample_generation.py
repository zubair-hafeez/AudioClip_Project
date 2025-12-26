import os
import argparse
import torch
import random
import math
from tqdm import tqdm

from Models.VQVAE import VQVAE2D
from Models.cond_uncond_SEDD import DiscreteDiffusionTransformer

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DATASETS = ["full60", "mixed23", "german40"]


def ensure_dir(p):
    os.makedirs(p, exist_ok=True)


def infer_hw(L):
    best = None
    for h in range(1, int(math.sqrt(L)) + 1):
        if L % h == 0:
            w = L // h
            score = abs(h - w)
            if best is None or score < best[0]:
                best = (score, h, w)
    if best is None:
        raise ValueError
    return best[1], best[2]


def get_decoder(vqvae):
    if hasattr(vqvae, "decoder"):
        return vqvae.decoder
    if hasattr(vqvae, "model") and hasattr(vqvae.model, "decoder"):
        return vqvae.model.decoder
    raise AttributeError


def get_embedding(vqvae):
    candidates = [
        ("quantizer", "quantizer", "embedding"),
        ("model", "quantizer", "quantizer", "embedding"),
        ("model", "quantizer", "embedding"),
        ("quantizer", "embedding"),
    ]
    for path in candidates:
        obj = vqvae
        ok = True
        for p in path:
            if not hasattr(obj, p):
                ok = False
                break
            obj = getattr(obj, p)
        if ok and hasattr(obj, "weight"):
            return obj
    raise AttributeError


@torch.no_grad()
def vqvae_decode_tokens(vqvae, tokens, hw):
    if tokens.dim() == 1:
        tokens = tokens.unsqueeze(0)
    B, L = tokens.shape
    h, w = hw
    emb = get_embedding(vqvae)
    dec = get_decoder(vqvae)
    z = emb(tokens.to(DEVICE))
    z = z.view(B, h, w, -1).permute(0, 3, 1, 2).contiguous()
    return dec(z)


def load_vqvae(pt_path):
    model = VQVAE2D(
        in_channels=2,
        out_channels=2,
        num_embeddings=512,
        embedding_dim=256,
    )
    model.load_state_dict(torch.load(pt_path, map_location=DEVICE))
    model.eval().to(DEVICE)
    return model


def load_sedd(pt_path, conditional):
    model = DiscreteDiffusionTransformer(conditional=conditional)
    model.load_state_dict(torch.load(pt_path, map_location=DEVICE))
    model.eval().to(DEVICE)
    return model


@torch.no_grad()
def sedd_sample(model, seq_len, prompt_tokens, num_steps):
    mask_id = model.mask_id
    vocab_size = model.hparams.vocab_size
    x = torch.full((1, seq_len), mask_id, device=DEVICE, dtype=torch.long)

    for t in tqdm(reversed(range(num_steps)), total=num_steps, leave=False, desc="diffusion"):
        t_tensor = torch.full((1,), t, device=DEVICE, dtype=torch.long)
        logits = model(x, t_tensor, prompt_tokens if model.conditional else None)

        temperature = 0.7
        probs = torch.softmax(logits / temperature, dim=-1)
        pred = torch.multinomial(probs.view(-1, vocab_size), 1).view(1, seq_len)

        mask = x == mask_id
        x[mask] = pred[mask]

    return x


@torch.no_grad()
def generate_one(dataset, mode, samples_per_digit, seq_len, out_root):
    tokens_pt = f"Dataset/tokens_dataset_{dataset}.pt"
    sedd_pt = f"models/{mode}_sedd_{dataset}.pt"
    vqvae_pt = "models/trained_vqvae.pt"

    token_data = torch.load(tokens_pt, map_location="cpu")
    prompt_pool = None
    if mode == "cond":
        prompt_pool = [d["prompt_tokens"] for d in token_data]

    vqvae = load_vqvae(vqvae_pt)
    sedd = load_sedd(sedd_pt, conditional=(mode == "cond"))
    hw = infer_hw(seq_len)

    for digit in range(10):
        out_dir = os.path.join(out_root, dataset, mode, f"digit_{digit}")
        ensure_dir(out_dir)

        for i in tqdm(range(samples_per_digit), desc=f"{dataset} | {mode} | digit {digit}"):
            prompt = None
            if mode == "cond":
                prompt = random.choice(prompt_pool).unsqueeze(0).to(DEVICE)

            audio_tokens = sedd_sample(
                sedd,
                seq_len=seq_len,
                prompt_tokens=prompt,
                num_steps=sedd.hparams.num_timesteps,
            )

            spec = vqvae_decode_tokens(vqvae, audio_tokens, hw).squeeze(0).cpu()

            torch.save(
                {
                    "spectrogram": spec,
                    "target_digit": digit,
                    "dataset": dataset,
                    "mode": mode,
                },
                os.path.join(out_dir, f"sample_{i:03d}.pt"),
            )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--dataset", choices=DATASETS)
    ap.add_argument("--cond", action="store_true")
    ap.add_argument("--uncond", action="store_true")
    ap.add_argument("--samples_per_digit", type=int, default=10)
    ap.add_argument("--seq_len", type=int, default=352)
    ap.add_argument("--out_root", default="Generation")
    args = ap.parse_args()

    if not args.cond and not args.uncond:
        raise ValueError("Use --cond and/or --uncond")

    datasets = DATASETS if args.all else [args.dataset]
    modes = []
    if args.cond:
        modes.append("cond")
    if args.uncond:
        modes.append("uncond")

    for ds in datasets:
        for mode in modes:
            generate_one(
                dataset=ds,
                mode=mode,
                samples_per_digit=args.samples_per_digit,
                seq_len=args.seq_len,
                out_root=args.out_root,
            )


if __name__ == "__main__":
    main()
