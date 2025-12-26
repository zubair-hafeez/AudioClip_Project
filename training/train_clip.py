import os
import sys
import argparse

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

DATASET_DIR = os.path.join(PROJECT_ROOT, "Dataset")
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints")
os.makedirs(DATASET_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

import torch
from torch.utils.data import DataLoader
from torch import optim
from tqdm import tqdm

from Dataset.AudioMNIST_SplitDataset import AudioMNIST_SplitDataset
from Models.CLIP import CLIP
from tokenizers import Tokenizer, models, trainers, pre_tokenizers



def train_bpe_tokenizer(dataset_mode, tokenizer_path, vocab_size=3000):
    dataset = AudioMNIST_SplitDataset(mode=dataset_mode)
    prompts = [dataset[i][1] for i in range(len(dataset))]

    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=["<pad>"])
    tokenizer.train_from_iterator(prompts, trainer=trainer)

    os.makedirs(os.path.dirname(tokenizer_path), exist_ok=True)
    tokenizer.save(tokenizer_path)
    return tokenizer


def train_clip(dataset_mode, tokenizer_path, epochs):
    tokenizer = Tokenizer.from_file(tokenizer_path)

    def tokenize(text, max_len=32):
        enc = tokenizer.encode(text)
        ids = enc.ids[:max_len]
        ids += [0] * (max_len - len(ids))
        mask = [1 if x != 0 else 0 for x in ids]
        return torch.tensor(ids), torch.tensor(mask)

    dataset = AudioMNIST_SplitDataset(mode=dataset_mode)
    loader = DataLoader(dataset, batch_size=64, shuffle=True, num_workers=4, pin_memory=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = CLIP(
        emb_dim=512,
        vit_width=512,
        n_patches=44,
        patch_dim=256,
        vit_layers=8,
        vit_heads=8,
        vocab_size=tokenizer.get_vocab_size(),
        text_width=512,
        max_seq_length=32,
        text_heads=8,
        text_layers=8
    ).to(device)

    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)

    ckpt_dir = os.path.join(CHECKPOINT_DIR, f"clip_{dataset_mode}")
    os.makedirs(ckpt_dir, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        pbar = tqdm(loader, desc=f"[{dataset_mode}] Epoch {epoch}/{epochs}")
        for audio, prompts in pbar:
            audio = audio.to(device)
            B, C, F, T = audio.shape
            audio_patches = audio.permute(0, 3, 1, 2).reshape(B, T, 256)

            tokens, masks = zip(*(tokenize(p) for p in prompts))
            text_tokens = torch.stack(tokens).long().to(device)
            mask_1d = torch.stack(masks).to(device)
            mask = mask_1d.unsqueeze(1).repeat(1, mask_1d.size(1), 1)

            optimizer.zero_grad()
            loss = model(audio_patches, text_tokens, mask)
            loss.backward()
            optimizer.step()
            pbar.set_postfix(loss=loss.item())

        torch.save(model.state_dict(), os.path.join(ckpt_dir, f"epoch{epoch}.pt"))

    model.eval()
    out = []
    extract_loader = DataLoader(dataset, batch_size=1, shuffle=False)

    for audio, prompt in tqdm(extract_loader):
        audio = audio.to(device)
        B, C, F, T = audio.shape
        patches = audio.permute(0, 3, 1, 2).reshape(B, T, 256)

        tok, m = tokenize(prompt[0])
        tok = tok.unsqueeze(0).to(device)
        mask = m.unsqueeze(0).unsqueeze(1).repeat(1, m.size(0), 1).to(device)

        with torch.no_grad():
            audio_emb = model.project(audio_patches=patches)
            text_emb = model.project(text_tokens=tok, mask=mask)

        out.append({
            "spectrogram": audio.cpu(),
            "prompt": prompt[0],
            "audio_embedding": audio_emb.cpu(),
            "text_embedding": text_emb.cpu()
        })

    out_path = os.path.join(DATASET_DIR, f"clip_dataset_{dataset_mode}.pt")
    torch.save(out, out_path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["full60", "mixed23", "german40", "all3"])
    ap.add_argument("--epochs", type=int, default=100)
    args = ap.parse_args()

    modes = ["full60", "mixed23", "german40"] if args.mode == "all3" else [args.mode]

    for mode in modes:
        tokenizer_path = os.path.join(DATASET_DIR, f"bpe_tokenizer_{mode}.json")
        train_bpe_tokenizer(mode, tokenizer_path)
        train_clip(mode, tokenizer_path, args.epochs)
