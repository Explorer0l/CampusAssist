# all-MiniLM-L6-v2

This ready-made model turns a sentence into 384 numbers that stand for its meaning. We didn't make it, and we didn't change it: our own models learn from its numbers.

| | |
| --- | --- |
| Page | https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2 |
| Version | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` |
| Files | `onnx/model_quint8_avx2.onnx`, the model with rounded weights, and `tokenizer.json`, its word list |
| License | Apache License 2.0, in `LICENSE` |

`campusassist/meaning.py` runs it with ONNX Runtime. It needs no internet connection.
