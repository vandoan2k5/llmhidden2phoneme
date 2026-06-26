import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .config import IGNORE_INDEX
from .data import TokenClassificationCollator, prepare_dataset, set_seed
from .modeling import build_probe_from_args, load_tokenizer, save_probe_checkpoint


def collect_predictions(logits: torch.Tensor, labels: torch.Tensor) -> tuple[list[int], list[int]]:
    preds = logits.argmax(dim=-1).detach().cpu()
    golds = labels.detach().cpu()
    mask = golds.ne(IGNORE_INDEX)
    return preds[mask].tolist(), golds[mask].tolist()


def evaluate(model: Any, dataloader: DataLoader) -> dict[str, Any]:
    model.eval()
    all_preds: list[int] = []
    all_golds: list[int] = []
    total_loss = 0.0
    total_steps = 0

    with torch.no_grad():
        for batch in dataloader:
            logits = model(batch.input_ids, batch.attention_mask, batch.token_mask)
            labels = batch.labels.to(model.probe_device)
            loss = F.cross_entropy(logits.view(-1, 2), labels.view(-1), ignore_index=IGNORE_INDEX)
            preds, golds = collect_predictions(logits, batch.labels)
            all_preds.extend(preds)
            all_golds.extend(golds)
            total_loss += loss.item()
            total_steps += 1

    report = classification_report(
        all_golds,
        all_preds,
        labels=[0, 1],
        target_names=["vi", "en"],
        zero_division=0,
        output_dict=True,
    )
    return {
        "loss": total_loss / max(total_steps, 1),
        "accuracy": accuracy_score(all_golds, all_preds),
        "macro_f1": f1_score(all_golds, all_preds, average="macro"),
        "report": report,
    }


def train_probe(args: Any) -> None:
    set_seed(args.seed)
    tokenizer = load_tokenizer(args.model_name)

    dataset = prepare_dataset(
        tokenizer=tokenizer,
        split=args.dataset_split,
        max_samples=args.max_samples,
        max_length=args.max_length,
        system_prompt_template=args.system_prompt_template,
        user_prompt=args.user_prompt,
    )

    indices = list(range(len(dataset)))
    train_idx, val_idx = train_test_split(indices, test_size=args.val_ratio, random_state=args.seed)
    train_dataset = dataset.select(train_idx)
    val_dataset = dataset.select(val_idx)

    collator = TokenClassificationCollator(tokenizer)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collator)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collator)

    model = build_probe_from_args(args)
    optimizer = AdamW(model.classifier.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

    best_macro_f1 = -math.inf
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        progress = tqdm(train_loader, desc=f"Epoch {epoch}")
        running_loss = 0.0

        for step, batch in enumerate(progress, start=1):
            logits = model(batch.input_ids, batch.attention_mask, batch.token_mask)
            labels = batch.labels.to(model.probe_device)
            loss = F.cross_entropy(logits.view(-1, 2), labels.view(-1), ignore_index=IGNORE_INDEX)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            progress.set_postfix(loss=f"{running_loss / step:.4f}")

        metrics = evaluate(model, val_loader)
        print(
            json.dumps(
                {
                    "epoch": epoch,
                    "train_loss": running_loss / max(len(train_loader), 1),
                    "val_loss": metrics["loss"],
                    "val_accuracy": metrics["accuracy"],
                    "val_macro_f1": metrics["macro_f1"],
                },
                ensure_ascii=False,
            )
        )

        if metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = metrics["macro_f1"]
            save_probe_checkpoint(output_dir / "best_probe.pt", model, args, metrics)

    final_metrics = evaluate(model, val_loader)
    with (output_dir / "final_metrics.json").open("w", encoding="utf-8") as fp:
        json.dump(final_metrics, fp, ensure_ascii=False, indent=2)
