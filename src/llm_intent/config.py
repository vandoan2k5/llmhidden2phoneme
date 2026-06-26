DATASET_NAME = "luvox-ai/interleaved_vi_en"
DATASET_CONFIG = "interleaved_subset"
TEXT_COLUMN = "text"
MODEL_NAME = "Qwen/Qwen3-0.6B"
SYSTEM_PROMPT_TEMPLATE = "Hãy đọc lại toàn bộ câu này: {plain_text}"
USER_PROMPT = "Hãy lặp lại nguyên văn đúng từng ký tự của câu mẫu."
IGNORE_INDEX = -100
LABEL_NAMES = {0: "vi", 1: "en"}
