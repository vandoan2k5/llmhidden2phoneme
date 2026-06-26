import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from llm_intent.inference import run_inference


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Token-level inference for a single input text.")
    parser.add_argument("--checkpoint-path", required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--text-is-tagged", action="store_true")
    parser.add_argument("--system-prompt-template", default=None)
    parser.add_argument("--user-prompt", default=None)
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    run_inference(args)
