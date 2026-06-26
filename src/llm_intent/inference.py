import json
from typing import Any

import torch
import torch.nn.functional as F

from .config import IGNORE_INDEX, LABEL_NAMES, SYSTEM_PROMPT_TEMPLATE, USER_PROMPT
from .data import build_probe_example, parse_interleaved_text
from .modeling import load_tokenizer, load_trained_probe


def predict_text(
    checkpoint_path: str,
    text: str,
    max_length: int | None = None,
    text_is_tagged: bool = False,
    system_prompt_template: str | None = None,
    user_prompt: str | None = None,
) -> dict[str, Any]:
    model, checkpoint = load_trained_probe(checkpoint_path)
    config = checkpoint["config"]
    tokenizer = load_tokenizer(config["model_name"])

    if text_is_tagged:
        plain_text, char_labels = parse_interleaved_text(text)
    else:
        plain_text, char_labels = text, None

    effective_max_length = max_length if max_length is not None else config["max_length"]
    effective_system_prompt_template = system_prompt_template or config.get("system_prompt_template") or SYSTEM_PROMPT_TEMPLATE
    effective_user_prompt = user_prompt or config.get("user_prompt") or USER_PROMPT
    example = build_probe_example(
        tokenizer,
        plain_text,
        char_labels,
        max_length=effective_max_length,
        system_prompt_template=effective_system_prompt_template,
        user_prompt=effective_user_prompt,
    )
    if example is None:
        raise ValueError("Text could not be encoded under the current max_length.")

    input_ids = torch.tensor([example["input_ids"]], dtype=torch.long)
    attention_mask = torch.tensor([example["attention_mask"]], dtype=torch.long)
    token_mask = torch.tensor(
        [[0] * example["target_start"] + [1] * example["target_len"] + [0] * (len(example["input_ids"]) - example["target_start"] - example["target_len"])],
        dtype=torch.bool,
    )

    with torch.no_grad():
        logits = model(input_ids, attention_mask, token_mask)
        probs = F.softmax(logits, dim=-1)[0].detach().cpu()
        pred_ids = probs.argmax(dim=-1).tolist()

    tokens = tokenizer.convert_ids_to_tokens(example["assistant_input_ids"])
    offsets = example["assistant_offsets"]
    gold_token_labels = example["token_labels"]

    token_rows = []
    for idx, (token, offset, pred_id, prob_pair) in enumerate(zip(tokens, offsets, pred_ids, probs.tolist(), strict=True)):
        start, end = offset
        row = {
            "index": idx,
            "token": token,
            "text": plain_text[start:end],
            "char_start": start,
            "char_end": end,
            "pred_label": LABEL_NAMES[pred_id],
            "prob_vi": round(prob_pair[0], 6),
            "prob_en": round(prob_pair[1], 6),
        }
        if gold_token_labels is not None and gold_token_labels[idx] != IGNORE_INDEX:
            row["gold_label"] = LABEL_NAMES[gold_token_labels[idx]]
        token_rows.append(row)

    return {
        "text": plain_text,
        "config": {
            "model_name": config["model_name"],
            "max_length": effective_max_length,
            "system_prompt_template": effective_system_prompt_template,
            "user_prompt": effective_user_prompt,
            "resolved_system_prompt": example["system_prompt"],
        },
        "checkpoint_metrics": checkpoint.get("metrics", {}),
        "tokens": token_rows,
    }


def run_inference(args: Any) -> None:
    result = predict_text(
        checkpoint_path=args.checkpoint_path,
        text=args.text,
        max_length=args.max_length,
        text_is_tagged=args.text_is_tagged,
        system_prompt_template=args.system_prompt_template,
        user_prompt=args.user_prompt,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
