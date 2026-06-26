from pathlib import Path
from typing import Any

import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import MODEL_NAME


def load_tokenizer(model_name: str = MODEL_NAME) -> AutoTokenizer:
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


class FrozenQwenTokenProbe(nn.Module):
    def __init__(self, model_name: str, layer_index: int | None, hidden_dim: int, dropout: float):
        super().__init__()
        self.backbone = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype="auto",
            device_map="auto",
        )
        self.backbone.config.use_cache = False
        self.backbone.eval()

        for param in self.backbone.parameters():
            param.requires_grad = False

        hidden_size = self.backbone.config.hidden_size
        self.layer_index = layer_index
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )

    @property
    def backbone_device(self) -> torch.device:
        return next(self.backbone.parameters()).device

    @property
    def probe_device(self) -> torch.device:
        return next(self.classifier.parameters()).device

    @property
    def probe_dtype(self) -> torch.dtype:
        return next(self.classifier.parameters()).dtype

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, token_mask: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            outputs = self.backbone(
                input_ids=input_ids.to(self.backbone_device),
                attention_mask=attention_mask.to(self.backbone_device),
                output_hidden_states=True,
                return_dict=True,
            )

        hidden_states = outputs.hidden_states
        selected_hidden = hidden_states[self.layer_index] if self.layer_index is not None else hidden_states[-1]
        selected_hidden = selected_hidden.to(device=self.probe_device, dtype=self.probe_dtype)
        token_mask = token_mask.to(self.probe_device)

        batch_hidden: list[torch.Tensor] = []
        max_target_len = int(token_mask.sum(dim=1).max().item())
        hidden_size = selected_hidden.size(-1)

        for sample_hidden, sample_mask in zip(selected_hidden, token_mask, strict=True):
            target_hidden = sample_hidden[sample_mask]
            if target_hidden.size(0) < max_target_len:
                pad = torch.zeros(
                    max_target_len - target_hidden.size(0),
                    hidden_size,
                    device=target_hidden.device,
                    dtype=target_hidden.dtype,
                )
                target_hidden = torch.cat([target_hidden, pad], dim=0)
            batch_hidden.append(target_hidden)

        stacked_hidden = torch.stack(batch_hidden, dim=0)
        return self.classifier(stacked_hidden)


def build_probe_from_args(args: Any) -> FrozenQwenTokenProbe:
    model = FrozenQwenTokenProbe(
        model_name=args.model_name,
        layer_index=args.layer_index,
        hidden_dim=args.probe_hidden_dim,
        dropout=args.dropout,
    )
    probe_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.classifier.to(probe_device)
    return model


def _sanitize_config(args: Any) -> dict[str, Any]:
    raw_config = vars(args).copy()
    raw_config.pop("func", None)
    return raw_config


def save_probe_checkpoint(path: str | Path, model: FrozenQwenTokenProbe, args: Any, metrics: dict[str, Any]) -> None:
    torch.save(
        {
            "classifier_state_dict": model.classifier.state_dict(),
            "config": _sanitize_config(args),
            "metrics": metrics,
        },
        Path(path),
    )


def load_trained_probe(checkpoint_path: str | Path) -> tuple[FrozenQwenTokenProbe, dict[str, Any]]:
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
    except Exception as exc:
        message = str(exc)
        if "Weights only load failed" not in message:
            raise
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    config = checkpoint["config"]
    if "func" in config:
        config = config.copy()
        config.pop("func", None)
        checkpoint["config"] = config

    model = FrozenQwenTokenProbe(
        model_name=config["model_name"],
        layer_index=config["layer_index"],
        hidden_dim=config["probe_hidden_dim"],
        dropout=config["dropout"],
    )
    probe_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.classifier.load_state_dict(checkpoint["classifier_state_dict"])
    model.classifier.to(probe_device)
    model.eval()
    return model, checkpoint
