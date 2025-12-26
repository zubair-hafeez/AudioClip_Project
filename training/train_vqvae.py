
"""
Train Audio VQVAE2D (MONAI) on spectrograms from clip_dataset.pt.

Expected clip_dataset.pt: list[dict] with key "spectrogram" (or "audio_spectrogram"/"spec")
Each spectrogram is Tensor like (2,H,W) or (1,2,H,W)

Saves:
- checkpoints/vqvae_audio/*.ckpt   (lightning)
- models/vqvae_2d_best.pt         (state_dict)
"""

import os
import argparse
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
import lightning.pytorch as pl
from lightning.pytorch.callbacks import ModelCheckpoint, LearningRateMonitor

from Models.VQVAE import VQVAE2D


def _infer_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ClipSpectrogramDataset(Dataset):
    def __init__(self, clip_dataset_pt: str):
        raw = torch.load(clip_dataset_pt, map_location="cpu")
        if not isinstance(raw, (list, tuple)):
            raise ValueError("clip_dataset.pt must be a list of dicts.")
        self.raw = raw

    def __len__(self):
        return len(self.raw)

    def __getitem__(self, idx):
        item = self.raw[idx]
        spec = item.get("spectrogram", item.get("audio_spectrogram", item.get("spec")))
        if spec is None:
            raise KeyError("Item missing 'spectrogram' (or 'audio_spectrogram'/'spec').")
        if not torch.is_tensor(spec):
            spec = torch.tensor(spec)

        # Ensure (B?, C, H, W) later; here return (C,H,W)
        if spec.ndim == 4:
            spec = spec.squeeze(0)
        if spec.ndim != 3:
            raise ValueError(f"Spectrogram must be 3D (C,H,W) (got {spec.shape}).")
        if spec.size(0) != 2:
            # If you used different channels, adapt here
            raise ValueError(f"Expected 2-channel spectrogram, got C={spec.size(0)}.")

        # Lightning VQVAE2D training_step expects (x, _)
        return spec.float(), torch.tensor(0, dtype=torch.long)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip_dataset_pt", type=str, default="Dataset/clip_dataset.pt")
    ap.add_argument("--audio_vocab_size", type=int, default=512)
    ap.add_argument("--embedding_dim", type=int, default=256)  # typical; can be 256
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-5)
    ap.add_argument("--train_split", type=float, default=0.9)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--out_ckpt_dir", type=str, default="checkpoints/vqvae_audio")
    ap.add_argument("--out_model_path", type=str, default="models/trained_vqvae.pt")
    args = ap.parse_args()

    os.makedirs(args.out_ckpt_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.out_model_path), exist_ok=True)

    ds = ClipSpectrogramDataset(args.clip_dataset_pt)
    n_train = int(len(ds) * args.train_split)
    n_val = len(ds) - n_train
    ds_train, ds_val = random_split(ds, [n_train, n_val])

    dl_train = DataLoader(ds_train, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    dl_val = DataLoader(ds_val, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model = VQVAE2D(
        in_channels=2,
        out_channels=2,
        num_embeddings=args.audio_vocab_size,
        embedding_dim=args.embedding_dim,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
    )

    ckpt_cb = ModelCheckpoint(
        dirpath=args.out_ckpt_dir,
        filename="vqvae_audio-{epoch:02d}-{val_total_loss:.4f}",
        monitor="val_total_loss",
        mode="min",
        save_top_k=1,
    )
    lr_cb = LearningRateMonitor(logging_interval="step")

    trainer = pl.Trainer(
        max_epochs=args.epochs,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        callbacks=[ckpt_cb, lr_cb],
        log_every_n_steps=10,
    )

    trainer.fit(model, dl_train, dl_val)

    best = ckpt_cb.best_model_path
    print("Best ckpt:", best)

    # Save state_dict (compatible with your training loader)
    best_model = VQVAE2D.load_from_checkpoint(best)
    torch.save(best_model.state_dict(), args.out_model_path)
    print("Saved:", args.out_model_path)


if __name__ == "__main__":
    main()
