# llm-intent

Pipeline này probe hidden states của `Qwen/Qwen3-0.6B` trên dữ liệu `luvox-ai/interleaved_vi_en` để phân loại từng token là `vi` hay `en`, trong khi backbone Qwen được freeze hoàn toàn.

## Cấu trúc thư mục

```text
.
├── main.py                  # CLI tổng: inspect, train, generate-check, infer
├── inference.py             # entrypoint suy luận nhanh cho 1 text
├── src/llm_intent/
│   ├── cli.py               # argparse và route command
│   ├── config.py            # hằng số dataset/model
│   ├── data.py              # parse <en>, build prompt, collator
│   ├── modeling.py          # frozen Qwen + MLP probe
│   ├── training.py          # train/eval
│   ├── inference.py         # predict token-level cho text mới
│   └── inspection.py        # inspect dataset và generation sanity check
└── pyproject.toml
```

## Dataset dùng thật

Repo hiện dùng:

- dataset: `luvox-ai/interleaved_vi_en`
- config khả dụng trên HF: `interleaved_subset`
- split: `train`
- column: `text`

Tên config `interleaved_vi_en` không tồn tại trên dataset hiện tại; config thực tế mà thư viện `datasets` load được là `interleaved_subset`.

## Ý tưởng thí nghiệm

Mỗi sample dạng:

```text
Là một <en>office worker</en>, Nguyễn Thị Hoa có <en>experience in using basic software</en>...
```

được xử lý thành:

- `plain_text`: bỏ thẻ `<en>...</en>`
- `char_labels`: nhãn theo ký tự, `1=en`, `0=vi`

Prompt đưa vào Qwen:

- `system`: `Hãy đọc lại toàn bộ câu này: {plain_text}`
- `user`: `Hãy lặp lại nguyên văn đúng từng ký tự của câu mẫu.`
- `assistant`: teacher-forced bằng chính `plain_text`

Probe chỉ lấy hidden states trên span token tương ứng với phần `assistant`, sau đó đưa qua MLP `hidden_size -> probe_hidden_dim -> 2`.

## Cài đặt

```bash
pip install -e .
```

Nếu bạn vẫn thấy dòng:

```text
Error in sitecustomize: ModuleNotFoundError: No module named 'wrapt'
```

thì cài lại dependencies hoặc chạy:

```bash
pip install wrapt
```

## Cách chạy

Kiểm tra token-label alignment:

```bash
python main.py inspect --num-samples 3
```

Huấn luyện probe:

```bash
python main.py train \
  --max-samples 2000 \
  --batch-size 4 \
  --epochs 3 \
  --output-dir artifacts
```

Kiểm tra generation tự do với cùng prompt:

```bash
python main.py generate-check --sample-index 0
```

Suy luận cho text mới:

```bash
python inference.py \
  --checkpoint-path artifacts/best_probe.pt \
  --text "Là một office worker, Nguyễn Thị Hoa có experience in using basic software."
```

Nếu text đầu vào vẫn còn thẻ `<en>` và bạn muốn so với gold label:

```bash
python inference.py \
  --checkpoint-path artifacts/best_probe.pt \
  --text "Là một <en>office worker</en>, Nguyễn Thị Hoa có <en>experience in using basic software</en>." \
  --text-is-tagged
```

## File output

- `artifacts/best_probe.pt`: checkpoint probe tốt nhất
- `artifacts/final_metrics.json`: metrics validation cuối cùng

## Sửa lỗi đã áp dụng

- Đã sửa lỗi `RuntimeError: mat1 and mat2 must have the same dtype, but got BFloat16 and Float` bằng cách ép hidden states của Qwen sang đúng dtype của classifier trước khi đi qua MLP.
- Đã sửa dataset config mặc định về `interleaved_subset`, vì đó là config thực sự tồn tại của `luvox-ai/interleaved_vi_en`.

## Ghi chú

- Pipeline này dùng `teacher forcing`, không dùng hidden state của phần text sinh tự do trong `generate()`, vì mục tiêu là probe representation theo token dưới cùng một context cố định.
- Nếu sample dài hơn `--max-length`, phần assistant phía sau sẽ bị cắt.
