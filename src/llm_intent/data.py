import random
from dataclasses import dataclass
from typing import Any

import torch
from datasets import Dataset, load_dataset
from tqdm.auto import tqdm
from transformers import AutoTokenizer

from .config import DATASET_CONFIG, DATASET_NAME, IGNORE_INDEX, SYSTEM_PROMPT_TEMPLATE, TEXT_COLUMN, USER_PROMPT


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_interleaved_text(text: str) -> tuple[str, list[int]]:
    plain_chars: list[str] = []
    char_labels: list[int] = []
    cursor = 0
    in_english = False

    while cursor < len(text):
        if text.startswith("<en>", cursor):
            in_english = True
            cursor += 4
            continue
        if text.startswith("</en>", cursor):
            in_english = False
            cursor += 5
            continue

        plain_chars.append(text[cursor])
        char_labels.append(1 if in_english else 0)
        cursor += 1

    return "".join(plain_chars), char_labels


def labels_from_offsets(offsets: list[tuple[int, int]], char_labels: list[int]) -> list[int]:
    labels: list[int] = []
    for start, end in offsets:
        if end <= start:
            labels.append(IGNORE_INDEX)
            continue

        covered = char_labels[start:end]
        if not covered:
            labels.append(IGNORE_INDEX)
            continue

        en_votes = sum(covered)
        vi_votes = len(covered) - en_votes
        labels.append(1 if en_votes > vi_votes else 0)

    return labels


def render_system_prompt(plain_text: str, system_prompt_template: str = SYSTEM_PROMPT_TEMPLATE) -> str:
    return system_prompt_template.format(plain_text=plain_text)


def build_messages(
    plain_text: str,
    system_prompt_template: str = SYSTEM_PROMPT_TEMPLATE,
    user_prompt: str = USER_PROMPT,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    prompt = render_system_prompt(plain_text, system_prompt_template=system_prompt_template)
    prefix_messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": user_prompt},
    ]
    full_messages = prefix_messages + [{"role": "assistant", "content": plain_text}]
    return prefix_messages, full_messages


def build_probe_example(
    tokenizer: AutoTokenizer,
    plain_text: str,
    char_labels: list[int] | None,
    max_length: int,
    system_prompt_template: str = SYSTEM_PROMPT_TEMPLATE,
    user_prompt: str = USER_PROMPT,
) -> dict[str, Any] | None:
    prefix_messages, full_messages = build_messages(
        plain_text,
        system_prompt_template=system_prompt_template,
        user_prompt=user_prompt,
    )

    prefix_text = tokenizer.apply_chat_template(
        prefix_messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    full_text = tokenizer.apply_chat_template(
        full_messages,
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,
    )

    prefix_encoding = tokenizer(prefix_text, add_special_tokens=False)
    full_encoding = tokenizer(
        full_text,
        add_special_tokens=False,
        truncation=True,
        max_length=max_length,
    )
    assistant_encoding = tokenizer(
        plain_text,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )

    prefix_len = len(prefix_encoding["input_ids"])
    full_ids = full_encoding["input_ids"]
    assistant_ids = assistant_encoding["input_ids"]

    if prefix_len >= len(full_ids):
        return None

    available_target_len = min(len(assistant_ids), len(full_ids) - prefix_len)
    if available_target_len <= 0:
        return None

    token_labels: list[int] | None = None
    if char_labels is not None:
        token_labels = labels_from_offsets(assistant_encoding["offset_mapping"], char_labels)[:available_target_len]

    return {
        "plain_text": plain_text,
        "system_prompt": render_system_prompt(plain_text, system_prompt_template=system_prompt_template),
        "system_prompt_template": system_prompt_template,
        "user_prompt": user_prompt,
        "input_ids": full_ids,
        "attention_mask": full_encoding["attention_mask"],
        "target_start": prefix_len,
        "target_len": available_target_len,
        "token_labels": token_labels,
        "assistant_input_ids": assistant_ids[:available_target_len],
        "assistant_offsets": assistant_encoding["offset_mapping"][:available_target_len],
    }


def encode_dataset_example(
    tokenizer: AutoTokenizer,
    tagged_text: str,
    max_length: int,
    system_prompt_template: str = SYSTEM_PROMPT_TEMPLATE,
    user_prompt: str = USER_PROMPT,
) -> dict[str, Any] | None:
    plain_text, char_labels = parse_interleaved_text(tagged_text)
    return build_probe_example(
        tokenizer,
        plain_text,
        char_labels,
        max_length=max_length,
        system_prompt_template=system_prompt_template,
        user_prompt=user_prompt,
    )


def prepare_dataset(
    tokenizer: AutoTokenizer,
    split: str,
    max_samples: int | None,
    max_length: int,
    system_prompt_template: str = SYSTEM_PROMPT_TEMPLATE,
    user_prompt: str = USER_PROMPT,
) -> Dataset:
    raw_dataset = load_dataset(DATASET_NAME, DATASET_CONFIG, split=split)
    if max_samples is not None:
        raw_dataset = raw_dataset.select(range(min(max_samples, len(raw_dataset))))

    records: list[dict[str, Any]] = []
    for sample in tqdm(raw_dataset, desc="Preparing dataset"):
        encoded = encode_dataset_example(
            tokenizer,
            sample[TEXT_COLUMN],
            max_length=max_length,
            system_prompt_template=system_prompt_template,
            user_prompt=user_prompt,
        )
        if encoded is None:
            continue

        records.append(
            {
                "plain_text": encoded["plain_text"],
                "input_ids": encoded["input_ids"],
                "attention_mask": encoded["attention_mask"],
                "target_start": encoded["target_start"],
                "target_len": encoded["target_len"],
                "token_labels": encoded["token_labels"],
            }
        )

    if not records:
        raise RuntimeError("No usable examples were produced from the dataset.")

    return Dataset.from_list(records)


@dataclass
class Batch:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    token_mask: torch.Tensor
    labels: torch.Tensor
    plain_texts: list[str]


class TokenClassificationCollator:
    def __init__(self, tokenizer: AutoTokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features: list[dict[str, Any]]) -> Batch:
        max_seq_len = max(len(feature["input_ids"]) for feature in features)
        max_target_len = max(feature["target_len"] for feature in features)
        pad_token_id = self.tokenizer.pad_token_id

        input_ids = []
        attention_mask = []
        token_mask = []
        labels = []
        plain_texts = []

        for feature in features:
            seq_len = len(feature["input_ids"])
            target_start = feature["target_start"]
            target_len = feature["target_len"]
            seq_pad = max_seq_len - seq_len
            target_pad = max_target_len - target_len

            input_ids.append(feature["input_ids"] + [pad_token_id] * seq_pad)
            attention_mask.append(feature["attention_mask"] + [0] * seq_pad)
            token_mask.append([0] * target_start + [1] * target_len + [0] * (max_seq_len - target_start - target_len))
            labels.append(feature["token_labels"] + [IGNORE_INDEX] * target_pad)
            plain_texts.append(feature["plain_text"])

        return Batch(
            input_ids=torch.tensor(input_ids, dtype=torch.long),
            attention_mask=torch.tensor(attention_mask, dtype=torch.long),
            token_mask=torch.tensor(token_mask, dtype=torch.bool),
            labels=torch.tensor(labels, dtype=torch.long),
            plain_texts=plain_texts,
        )
