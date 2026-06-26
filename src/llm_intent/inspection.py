import json
from typing import Any

from datasets import load_dataset
from transformers import AutoModelForCausalLM

from .config import DATASET_CONFIG, DATASET_NAME, LABEL_NAMES, TEXT_COLUMN
from .data import build_messages, encode_dataset_example, parse_interleaved_text
from .modeling import load_tokenizer


def inspect_samples(args: Any) -> None:
    tokenizer = load_tokenizer(args.model_name)
    dataset = load_dataset(DATASET_NAME, DATASET_CONFIG, split=args.dataset_split)

    for idx in range(min(args.num_samples, len(dataset))):
        raw_text = dataset[idx][TEXT_COLUMN]
        encoded = encode_dataset_example(
            tokenizer,
            raw_text,
            max_length=args.max_length,
            system_prompt_template=args.system_prompt_template,
            user_prompt=args.user_prompt,
        )
        if encoded is None:
            continue

        tokens = tokenizer.convert_ids_to_tokens(encoded["assistant_input_ids"])
        labeled_tokens = [
            {"token": token, "label": LABEL_NAMES[label]}
            for token, label in zip(tokens, encoded["token_labels"], strict=True)
        ]
        print(json.dumps({"index": idx, "text": encoded["plain_text"], "tokens": labeled_tokens}, ensure_ascii=False))


def generate_check(args: Any) -> None:
    tokenizer = load_tokenizer(args.model_name)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype="auto",
        device_map="auto",
    )

    dataset = load_dataset(DATASET_NAME, DATASET_CONFIG, split=args.dataset_split)
    sample = dataset[args.sample_index][TEXT_COLUMN]
    plain_text, _ = parse_interleaved_text(sample)
    messages, _ = build_messages(
        plain_text,
        system_prompt_template=args.system_prompt_template,
        user_prompt=args.user_prompt,
    )

    chat_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    model_inputs = tokenizer([chat_text], return_tensors="pt").to(model.device)
    generated_ids = model.generate(**model_inputs, max_new_tokens=args.max_new_tokens)
    output_ids = generated_ids[0][len(model_inputs.input_ids[0]) :].tolist()

    try:
        index = len(output_ids) - output_ids[::-1].index(151668)
    except ValueError:
        index = 0

    thinking_content = tokenizer.decode(output_ids[:index], skip_special_tokens=True).strip("\n")
    content = tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip("\n")

    print(json.dumps({"target": plain_text, "thinking_content": thinking_content, "generated": content}, ensure_ascii=False, indent=2))
