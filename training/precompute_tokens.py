import torch
from tqdm import tqdm
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from Models.VQVAE import VQVAE2D, VQVAE

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

AUDIO_SEQ_LEN = 352
PROMPT_SEQ_LEN = 16
PAD_VALUE = 0
MODES = ["full60", "mixed23", "german40"]

def pad_or_trunc(x, L):
    x = x.reshape(-1)
    if x.numel() > L:
        return x[:L]
    if x.numel() < L:
        return torch.cat([x, torch.full((L - x.numel(),), PAD_VALUE)])
    return x

@torch.no_grad()
def main():
    audio_ckpt = os.path.join(PROJECT_ROOT, "models", "trained_vqvae.pt")
    prompt_ckpt = os.path.join(PROJECT_ROOT, "Dataset", "vqvae_prompt.pt")

    vq_audio = VQVAE2D(
        in_channels=2,
        out_channels=2,
        num_embeddings=512,
        embedding_dim=256,
    ).to(DEVICE)
    vq_audio.load_state_dict(torch.load(audio_ckpt, map_location=DEVICE), strict=False)
    vq_audio.eval()
    vq_audio.encode_to_indices = lambda x: vq_audio.model.index_quantize(x)

    vq_clip = VQVAE(
        in_feat_dim=512,
        out_feat_dim=512,
        codebook_dim=512,
        codebook_slots=512,
    ).to(DEVICE)
    vq_clip.load_state_dict(torch.load(prompt_ckpt, map_location=DEVICE), strict=False)
    vq_clip.eval()

    def encode_clip(x):
        if x.ndim == 2:
            x = x.unsqueeze(-1)
        return vq_clip(x)[3]

    for mode in MODES:
        clip_pt = os.path.join(PROJECT_ROOT, "Dataset", f"clip_dataset_{mode}.pt")
        out_pt = os.path.join(PROJECT_ROOT, "Dataset", f"tokens_dataset_{mode}.pt")

        data = torch.load(clip_pt, map_location="cpu")
        out = []

        for item in tqdm(data, desc=f"Tokenizing {mode}"):
            txt = torch.tensor(item["text_embedding"]).float().to(DEVICE).reshape(1, -1)
            p = encode_clip(txt).cpu()
            p = pad_or_trunc(p, PROMPT_SEQ_LEN)

            spec = torch.tensor(item["spectrogram"]).float()
            if spec.ndim == 3:
                spec = spec.unsqueeze(0)
            spec = spec.to(DEVICE)

            a = vq_audio.encode_to_indices(spec).cpu()
            a = pad_or_trunc(a, AUDIO_SEQ_LEN)

            out.append({
                "audio_tokens": a.long(),
                "prompt_tokens": p.long(),
            })

        torch.save(out, out_pt)
        print("Saved:", out_pt)

if __name__ == "__main__":
    main()
