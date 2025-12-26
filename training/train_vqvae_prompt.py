
"""
Train VQVAE on CLIP text embeddings from clip_dataset.pt.

Important shape:
- CLIP text_embedding is (512,) or (1,512)
-  VQVAE (Conv1D) expects (B, 512, 1)

Saves:
- vqvae_clip.pt (state_dict)
"""

import argparse
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# Update this import to actual VQVAE class file.
from Models.VQVAE import VQVAE


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class ClipTextEmbeddingDataset(Dataset):
    def __init__(self, clip_dataset_pt: str):
        raw = torch.load(clip_dataset_pt, map_location="cpu")
        if not isinstance(raw, (list, tuple)):
            raise ValueError("clip_dataset.pt must be a list of dicts.")
        self.raw = raw
        if "text_embedding" not in self.raw[0]:
            raise KeyError("clip_dataset.pt items must contain 'text_embedding'.")

    def __len__(self):
        return len(self.raw)

    def __getitem__(self, idx):
        x = self.raw[idx]["text_embedding"]
        if not torch.is_tensor(x):
            x = torch.tensor(x)
        # Normalize shapes to (512,)
        if x.ndim == 2 and x.size(0) == 1:
            x = x.squeeze(0)
        x = x.reshape(-1).float()
        if x.numel() != 512:
            raise ValueError(f"Expected 512-d CLIP embedding, got {x.numel()}.")
        return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip_dataset_pt", type=str, default="Dataset/clip_dataset.pt")
    ap.add_argument("--codebook_slots", type=int, default=512)
    ap.add_argument("--codebook_dim", type=int, default=512)  
    ap.add_argument("--hidden_dim", type=int, default=128)
    ap.add_argument("--num_res_blocks", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--kl_coeff", type=float, default=1e-3)
    ap.add_argument("--cl_coeff", type=float, default=1e-4)
    ap.add_argument("--out_path", type=str, default="Dataset/vqvae_prompt.pt")
    args = ap.parse_args()

    ds = ClipTextEmbeddingDataset(args.clip_dataset_pt)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=4, drop_last=True)

    model = VQVAE(
        in_feat_dim=512,
        out_feat_dim=512,
        hidden_dim=args.hidden_dim,
        num_res_blocks=args.num_res_blocks,
        codebook_dim=args.codebook_dim,
        codebook_slots=args.codebook_slots,
        KL_coeff=args.kl_coeff,
        CL_coeff=args.cl_coeff,
    ).to(DEVICE)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    model.train()
    for epoch in range(args.epochs):
        last_loss = None
        for x in dl:
            x = x.to(DEVICE)               # (B, 512)
            x = x.unsqueeze(-1)            # (B, 512, 1)  <-- critical
            x_hat, _, _, _, KL, CL = model(x)
            loss = F.mse_loss(x_hat, x) + args.kl_coeff * KL + args.cl_coeff * CL
            opt.zero_grad()
            loss.backward()
            opt.step()
            last_loss = loss.item()

        print(f"Epoch {epoch:02d} | loss {last_loss:.4f}")

    torch.save(model.state_dict(), args.out_path)
    print("Saved", args.out_path)


if __name__ == "__main__":
    main()
