import os
import sys
import argparse

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)


import torch
from torch.utils.data import Dataset, DataLoader, random_split
import lightning.pytorch as pl
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger
from Models.cond_uncond_SEDD import DiscreteDiffusionTransformer

MODES = ["full60", "mixed23", "german40"]


class TokenDataset(Dataset):
    def __init__(self, pt):
        self.data = torch.load(pt)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        return {
            "audio_tokens": self.data[i]["audio_tokens"].long(),
            "prompt_tokens": self.data[i]["prompt_tokens"].long(),
        }


def train_one(tokens_pt, conditional, tag):
    assert os.path.exists(tokens_pt), tokens_pt
    dataset = TokenDataset(tokens_pt)
    n_train = int(0.85 * len(dataset))
    train_ds, val_ds = random_split(dataset, [n_train, len(dataset) - n_train])

    dl_train = DataLoader(train_ds, batch_size=64, shuffle=True)
    dl_val = DataLoader(val_ds, batch_size=64)

    model = DiscreteDiffusionTransformer(conditional=conditional)
    log_dir = os.path.join(PROJECT_ROOT, "logs")

    trainer = pl.Trainer(
        max_epochs=200,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        logger=TensorBoardLogger(log_dir, name=tag),
        callbacks=[ModelCheckpoint(monitor="val_loss", save_top_k=1)],
    )


    trainer.fit(model, dl_train, dl_val)
    
    models_dir = os.path.join(PROJECT_ROOT, "models")
    os.makedirs(models_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(models_dir, f"{tag}.pt"))

    print("Saved:", tag)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", action="store_true")
    ap.add_argument("--uncond", action="store_true")
    args = ap.parse_args()

    if not args.cond and not args.uncond:
        raise ValueError("Use --cond and/or --uncond")

    for mode in MODES:
        tokens_pt = os.path.join(PROJECT_ROOT, "Dataset", f"tokens_dataset_{mode}.pt")

        if args.cond:
            train_one(tokens_pt, True, f"cond_sedd_{mode}")

        if args.uncond:
            train_one(tokens_pt, False, f"uncond_sedd_{mode}")



if __name__ == "__main__":
    main()
