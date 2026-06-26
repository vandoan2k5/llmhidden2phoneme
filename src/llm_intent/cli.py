import argparse

from .config import MODEL_NAME, SYSTEM_PROMPT_TEMPLATE, USER_PROMPT
from .inference import run_inference
from .inspection import generate_check, inspect_samples
from .training import train_probe


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Token-level probing for Vietnamese-English interleaved text.")
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--dataset-split", default="train")
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--system-prompt-template", default=SYSTEM_PROMPT_TEMPLATE)
    parser.add_argument("--user-prompt", default=USER_PROMPT)

    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_parser = subparsers.add_parser("inspect", help="Inspect token-label alignment on dataset samples.")
    inspect_parser.add_argument("--num-samples", type=int, default=3)
    inspect_parser.set_defaults(func=inspect_samples)

    train_parser = subparsers.add_parser("train", help="Train an MLP probe over frozen Qwen hidden states.")
    train_parser.add_argument("--max-samples", type=int, default=2000)
    train_parser.add_argument("--val-ratio", type=float, default=0.1)
    train_parser.add_argument("--batch-size", type=int, default=4)
    train_parser.add_argument("--epochs", type=int, default=3)
    train_parser.add_argument("--learning-rate", type=float, default=3e-4)
    train_parser.add_argument("--weight-decay", type=float, default=0.01)
    train_parser.add_argument("--dropout", type=float, default=0.1)
    train_parser.add_argument("--probe-hidden-dim", type=int, default=512)
    train_parser.add_argument("--layer-index", type=int, default=-1)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument("--output-dir", default="artifacts")
    train_parser.set_defaults(func=train_probe)

    generate_parser = subparsers.add_parser("generate-check", help="Run free generation with the same prompt format.")
    generate_parser.add_argument("--sample-index", type=int, default=0)
    generate_parser.add_argument("--max-new-tokens", type=int, default=256)
    generate_parser.set_defaults(func=generate_check)

    infer_parser = subparsers.add_parser("infer", help="Predict vi/en per token for an input text.")
    infer_parser.add_argument("--checkpoint-path", required=True)
    infer_parser.add_argument("--text", required=True)
    infer_parser.add_argument("--text-is-tagged", action="store_true")
    infer_parser.add_argument("--system-prompt-template", default=None)
    infer_parser.add_argument("--user-prompt", default=None)
    infer_parser.set_defaults(func=run_inference)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)
