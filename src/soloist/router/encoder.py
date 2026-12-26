"""ModernBERT router: one encoder, two heads.

The first head predicts whether each LLM answers a prompt correctly, the second how many
tokens it will write. Predicting tokens matters because a small model that rambles can cost
more than a larger one that does not.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

from soloist.router.sprout import Outcomes

BACKBONE = "answerdotai/ModernBERT-base"
REVISION = "8949b909ec900327062f0ebf497f51aef5e6f0c8"


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 2
    batch_tokens: int = 4096
    max_length: int = 256
    lr: float = 5e-5
    head_lr: float = 5e-4
    weight_decay: float = 0.01
    warmup: float = 0.06
    token_loss: float = 0.2
    freeze_layers: int = 0
    seed: int = 0


class RouterNet(nn.Module):
    def __init__(self, n_models: int, backbone: nn.Module, hidden: int):
        super().__init__()
        self.backbone = backbone
        self.norm = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(0.1)
        self.accuracy = nn.Linear(hidden, n_models)
        self.tokens = nn.Linear(hidden, n_models)

    @classmethod
    def pretrained(cls, n_models: int) -> RouterNet:
        backbone = AutoModel.from_pretrained(
            BACKBONE, revision=REVISION, attn_implementation="sdpa", dtype=torch.float32
        )
        return cls(n_models, backbone, backbone.config.hidden_size)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        states = self.backbone(input_ids=input_ids, attention_mask=attention_mask)[0]
        mask = attention_mask.unsqueeze(-1).to(states.dtype)
        pooled = (states * mask).sum(1) / mask.sum(1).clamp(min=1)
        pooled = self.drop(self.norm(pooled.float()))
        return self.accuracy(pooled), self.tokens(pooled)


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _native_bf16() -> bool:
    """T4 and older cards only emulate bfloat16, which is slower than float16 with scaling."""
    return torch.cuda.is_bf16_supported(including_emulation=False)


def _autocast(device: torch.device):
    if device.type == "cuda" and not _native_bf16():
        return torch.autocast("cuda", dtype=torch.float16)
    enabled = device.type in {"cuda", "cpu"}
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=enabled)


def encode(tokenizer, prompts: list[str], max_length: int) -> list[list[int]]:
    """Keep the start and the end of long prompts: that is where the instructions sit."""
    ids = tokenizer([p[:40_000] for p in prompts], add_special_tokens=False)["input_ids"]
    room = max_length - 2
    head = room * 3 // 4
    out = []
    for row in ids:
        if len(row) > room:
            row = row[:head] + row[-(room - head) :]
        out.append([tokenizer.cls_token_id, *row, tokenizer.sep_token_id])
    return out


def token_batches(lengths: np.ndarray, batch_tokens: int, rng: np.random.Generator | None):
    """Group rows of similar length so little of each batch is padding."""
    noise = rng.uniform(0.9, 1.1, len(lengths)) if rng is not None else 1.0
    order = np.argsort(lengths * noise, kind="stable")
    batches, current, longest = [], [], 0
    for i in order:
        longest_next = max(longest, lengths[i])
        if current and longest_next * (len(current) + 1) > batch_tokens:
            batches.append(np.array(current))
            current, longest_next = [], lengths[i]
        current.append(i)
        longest = longest_next
    if current:
        batches.append(np.array(current))
    if rng is not None:
        rng.shuffle(batches)
    return batches


def _collate(rows: list[list[int]], pad: int, device: torch.device):
    width = max(len(r) for r in rows)
    ids = torch.full((len(rows), width), pad)
    mask = torch.zeros((len(rows), width), dtype=torch.long)
    for i, row in enumerate(rows):
        ids[i, : len(row)] = torch.tensor(row)
        mask[i, : len(row)] = 1
    return ids.to(device), mask.to(device)


class EncoderRouter:
    def __init__(self, net: RouterNet, tokenizer, models: list[str], centre, spread, max_length):
        self.net = net
        self.tokenizer = tokenizer
        self.models = models
        self.centre = np.asarray(centre, dtype=np.float32)
        self.spread = np.asarray(spread, dtype=np.float32)
        self.max_length = max_length
        self.device = pick_device()
        self.net.to(self.device)

    @classmethod
    def train(cls, data: Outcomes, config: TrainConfig = TrainConfig(), log=print):  # noqa: B008
        torch.manual_seed(config.seed)
        rng = np.random.default_rng(config.seed)
        tokenizer = AutoTokenizer.from_pretrained(BACKBONE, revision=REVISION)
        target = np.log1p(data.completion_tokens)
        centre, spread = target.mean(0), target.std(0) + 1e-6
        net = RouterNet.pretrained(len(data.models))
        router = cls(net, tokenizer, data.models, centre, spread, config.max_length)
        device = router.device

        for name, param in net.backbone.named_parameters():
            layer = name.split("layers.")[1].split(".")[0] if "layers." in name else None
            frozen = layer is None or int(layer) < config.freeze_layers
            if config.freeze_layers and frozen and not name.startswith("final_norm"):
                param.requires_grad_(False)
        body = [p for p in net.backbone.parameters() if p.requires_grad]
        heads = [p for n, p in net.named_parameters() if not n.startswith("backbone.")]
        optimiser = torch.optim.AdamW(
            [{"params": body, "lr": config.lr}, {"params": heads, "lr": config.head_lr}],
            weight_decay=config.weight_decay,
        )

        ids = encode(tokenizer, data.prompts, config.max_length)
        lengths = np.array([len(r) for r in ids])
        plan = [
            b
            for _ in range(config.epochs)
            for b in token_batches(lengths, config.batch_tokens, rng)
        ]
        warm = max(1, int(config.warmup * len(plan)))
        schedule = torch.optim.lr_scheduler.LambdaLR(
            optimiser,
            lambda s: min(
                (s + 1) / warm,
                0.5 * (1 + math.cos(math.pi * max(0, s - warm) / max(1, len(plan) - warm))),
            ),
        )
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and not _native_bf16())
        labels = torch.tensor(data.correct)
        amounts = torch.tensor((target - centre) / spread)
        started, running = time.perf_counter(), []
        net.train()
        for number, batch in enumerate(plan, 1):
            x, mask = _collate([ids[i] for i in batch], tokenizer.pad_token_id, device)
            with _autocast(device):
                accuracy, tokens = net(x, mask)
            loss = nn.functional.binary_cross_entropy_with_logits(
                accuracy.float(), labels[batch].to(device)
            ) + config.token_loss * nn.functional.smooth_l1_loss(
                tokens.float(), amounts[batch].to(device)
            )
            optimiser.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimiser)
            nn.utils.clip_grad_norm_([*body, *heads], 1.0)
            scaler.step(optimiser)
            scaler.update()
            schedule.step()
            running.append(loss.item())
            if number % 50 == 0 or number == len(plan):
                minutes = (time.perf_counter() - started) / 60
                recent = np.mean(running[-50:])
                log(f"step {number}/{len(plan)}  loss {recent:.4f}  {minutes:.1f} min")
        net.eval()
        return router

    @torch.inference_mode()
    def predict(
        self, prompts: list[str], batch_tokens: int = 8192
    ) -> tuple[np.ndarray, np.ndarray]:
        """Chance of a correct answer and expected completion tokens, per prompt and model."""
        self.net.eval()
        ids = encode(self.tokenizer, prompts, self.max_length)
        chance = np.zeros((len(ids), len(self.models)), dtype=np.float32)
        tokens = np.zeros_like(chance)
        for batch in token_batches(np.array([len(r) for r in ids]), batch_tokens, None):
            x, mask = _collate([ids[i] for i in batch], self.tokenizer.pad_token_id, self.device)
            with _autocast(self.device):
                accuracy, amount = self.net(x, mask)
            chance[batch] = accuracy.float().sigmoid().cpu().numpy()
            tokens[batch] = amount.float().cpu().numpy()
        return chance, np.expm1(tokens * self.spread + self.centre).clip(1)

    def save(self, folder: str | Path, config: TrainConfig | None = None) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        half = {k: v.detach().cpu().to(torch.float16) for k, v in self.net.state_dict().items()}
        torch.save(half, folder / "router.pt")
        self.net.backbone.config.save_pretrained(folder)
        self.tokenizer.save_pretrained(folder)
        meta = {
            "models": self.models,
            "centre": self.centre.tolist(),
            "spread": self.spread.tolist(),
            "max_length": self.max_length,
            "backbone": BACKBONE,
            "revision": REVISION,
            "training": asdict(config) if config else None,
        }
        (folder / "router.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, folder: str | Path) -> EncoderRouter:
        folder = Path(folder)
        meta = json.loads((folder / "router.json").read_text(encoding="utf-8"))
        backbone_config = AutoConfig.from_pretrained(folder)
        backbone = AutoModel.from_config(backbone_config, attn_implementation="sdpa")
        net = RouterNet(len(meta["models"]), backbone, backbone_config.hidden_size)
        state = torch.load(folder / "router.pt", map_location="cpu", weights_only=True)
        net.load_state_dict({k: v.float() for k, v in state.items()})
        net.eval()
        tokenizer = AutoTokenizer.from_pretrained(folder)
        return cls(
            net, tokenizer, meta["models"], meta["centre"], meta["spread"], meta["max_length"]
        )
