import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import lightning.pytorch as pl


class DiscreteNoiseSchedule(nn.Module):
    def __init__(self, num_timesteps, mask_id):
        super().__init__()
        steps = num_timesteps + 1
        x = torch.linspace(0, num_timesteps, steps)
        ac = torch.cos(((x / num_timesteps) + 0.008) / 1.008 * np.pi / 2) ** 2
        ac = ac / ac[0]
        betas = 1 - (ac[1:] / ac[:-1])
        self.register_buffer("alphas_cumprod", torch.cumprod(1 - betas, dim=0))
        self.mask_id = mask_id

    def q_sample(self, x, t):
        keep = self.alphas_cumprod[t].unsqueeze(-1)
        rand = torch.rand_like(x.float())
        x = x.clone()
        x[rand > keep] = self.mask_id
        return x


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len):
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-np.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class TimeEmbedding(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, t):
        return self.net(t.float().unsqueeze(-1) / 1000.0)


class DiscreteDiffusionTransformer(pl.LightningModule):
    def __init__(
        self,
        vocab_size=512,
        audio_seq_len=352,
        prompt_seq_len=16,
        d_model=128,
        nhead=8,
        num_layers=6,
        dim_feedforward=1024,
        dropout=0.1,
        num_timesteps=1000,
        lr=1e-4,
        conditional=True,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.conditional = conditional
        self.mask_id = vocab_size

        self.noise = DiscreteNoiseSchedule(num_timesteps, self.mask_id)

        self.token_emb = nn.Embedding(vocab_size + 1, d_model)
        total_len = audio_seq_len + (prompt_seq_len if conditional else 0)

        self.pos_enc = PositionalEncoding(d_model, total_len)
        self.time_emb = TimeEmbedding(d_model)

        enc = nn.TransformerEncoderLayer(
            d_model, nhead, dim_feedforward, dropout, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(enc, num_layers)
        self.out = nn.Linear(d_model, vocab_size)

    def forward(self, audio_tokens, t, prompt_tokens=None):
        x = self.token_emb(audio_tokens)
        x = self.pos_enc(x)
        x = x + self.time_emb(t).unsqueeze(1)

        if self.conditional:
            prompt_emb = self.token_emb(prompt_tokens)
            x = torch.cat([prompt_emb, x], dim=1)
            x[:, :prompt_emb.size(1)] += 0.5 * prompt_emb


        h = self.transformer(x)
        return self.out(h[:, -audio_tokens.size(1):])

    def _loss(self, audio_tokens, prompt_tokens):
        t = torch.randint(
            0, self.noise.alphas_cumprod.size(0),
            (audio_tokens.size(0),), device=audio_tokens.device
        )
        noisy = self.noise.q_sample(audio_tokens, t)
        logits = self(noisy, t, prompt_tokens if self.conditional else None)
        mask = noisy == self.mask_id
        return F.cross_entropy(
            logits.reshape(-1, logits.size(-1))[mask.reshape(-1)],
            audio_tokens.reshape(-1)[mask.reshape(-1)],
        )

    def training_step(self, batch, _):
        loss = self._loss(batch["audio_tokens"], batch["prompt_tokens"])
        self.log("train_loss", loss)
        return loss

    def validation_step(self, batch, _):
        loss = self._loss(batch["audio_tokens"], batch["prompt_tokens"])
        self.log("val_loss", loss)

    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=self.hparams.lr)
