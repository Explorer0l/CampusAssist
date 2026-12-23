# bge-large-en-v1.5

This ready-made model turns a sentence into 1024 numbers that stand for its meaning. We didn't make it, and we didn't change it: our own models learn from its numbers.

## Get the model

The model itself, `model_quantized.onnx` (337 MB), is not in Git, because GitHub takes no file over 100 MB. Put it into this folder, beside this README. You find it

- in the zip file of our project, or
- on Hugging Face: [download model_quantized.onnx](https://huggingface.co/Xenova/bge-large-en-v1.5/resolve/dfeef6070b90658e1b391a6940efdb0925c1de6f/onnx/model_quantized.onnx).

## About the model

| | |
| --- | --- |
| Page | https://huggingface.co/BAAI/bge-large-en-v1.5 |
| Files | `model_quantized.onnx`, the model with rounded weights, and `tokenizer.json`, its word list, both from https://huggingface.co/Xenova/bge-large-en-v1.5 |
| Version | `dfeef6070b90658e1b391a6940efdb0925c1de6f` |
| SHA-256 of the model | `4842b56e233be1cc74770f57f63b1ebb6cf357cca3dd73fcdec35c019f8a5d6e` |
| License | MIT License, in `LICENSE` |

`campusassist/meaning.py` runs it with ONNX Runtime. It needs no internet connection.

## Why this one

We trained our own models on top of four free models and compared them with 5-fold cross-validation on our practice questions:

| Ready-made model | File | Right topic | Right fact, if the topic is right | Questions answered with one fact |
| --- | --- | --- | --- | --- |
| all-MiniLM-L6-v2 | 23 MB | 92.0% | 78.7% | 66% |
| bge-small-en-v1.5 | 34 MB | 92.7% | 79.9% | 66% |
| bge-base-en-v1.5 | 110 MB | 94.0% | 81.6% | 73% |
| **bge-large-en-v1.5** | 337 MB | 94.1% | 84.8% | 79% |

In each case 85% of the answers with one fact are right, because `train.py` sets the threshold that way. The meaning counts double beside the words and letters, except for all-MiniLM-L6-v2, which does better without that.
