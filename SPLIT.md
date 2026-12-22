# Split a language model across computers

Run one decoder in order across two or more trusted computers. The controller holds the embedding and first layers. Each helper holds the next group of layers. The last helper picks the next token. The controller routes intermediate activations between stages over the paired connections.

Use this experimental CPU path when a supported model is too large for one machine's memory. Every stage must fit its host. The pipeline runs sequentially and recomputes the prefix at each step. Network latency can make a small model slower. Benchmark before switching a real workload.

## Try it without downloading weights

Use `py` or `python` on Windows or `python3` on macOS and Linux in place of `python` below. Run commands in the source folder. Use a fresh output path for every split.

1. On the controller, create a tiny example with two stages and a local reference with the same weights.

   ```sh
   python start.py split demo-parts --example --parts 2
   python start.py split demo-local --example --parts 1
   python start.py generate demo-local/part-00 --tokens 1 2 3 --steps 5
   ```

2. Copy only `demo-parts/part-01` to the helper's source folder using a private file transfer. On that helper run the following command. Keep the terminal open and the invitation private.

   ```sh
   python start.py worker --stage part-01
   ```

3. On the controller, pair the new helper session and run the same prediction.

   ```sh
   python start.py pair blue
   python start.py generate demo-parts/part-00 --via blue --tokens 1 2 3 --steps 5
   ```

4. Compare the five generated token IDs with the local reference. The example uses random weights to test the pipeline. Meaningful language output requires a trained checkpoint.

For three machines, split with `--parts 3`, give the next helper `part-02`, then use `--via blue green` if those are the aliases for parts 01 and 02. Splits have separate identifiers. Keep every part from the same split. The controller checks the ordered stages before sending the prompt activations. A missing stage stops inference. No other helper receives a fallback request.

## Use a trained decoder

Choose a local checkpoint you are authorized to use on the participating machines. The input folder needs a Hugging Face style `config.json` and the model's dense `.safetensors` files. Use a clean folder containing one model. This tool reads numeric tensors locally. It never downloads or executes model code.

```sh
python start.py split my-parts --source checkpoint --parts 2
```

Keep the output private. The split writes float32 weights in chunks. Allow roughly four bytes per parameter in additional disk space, plus a second embedding table if the input and output weights are tied. Stages are divided by decoder layer count. Embeddings and the output projection can make the end stages larger. The exporter needs access to the input files and enough output disk, but never loads every layer into RAM at once.

Transfer the additional parts, restart each worker with its new `--stage` path, and pair the new sessions. Supply IDs from the matching tokenizer with `--tokens`. To type a text prompt instead, install the optional `tokenizers` package in the controller's local environment.

| Platform | Command |
| --- | --- |
| Windows | `.\.venv\Scripts\python.exe -m pip install tokenizers` |
| macOS or Linux | `.venv/bin/python -m pip install tokenizers` |

```sh
python start.py generate my-parts/part-00 --via blue --tokenizer checkpoint/tokenizer.json --steps 12
```

The prompt is entered interactively. Apply the model's required prompt format yourself. Generation is greedy and runs for the requested number of steps. It does not apply a chat template or stop early on special tokens. Keep token IDs, text and intermediate activations private. Only use helpers you trust with the prompt and model.

## Scope and limits

- Supported checkpoints use the Llama architecture, dense F32, F16 or BF16 weights, RMS normalization, SiLU, full unscaled rotary embeddings and standard or grouped-query attention. Biases, sliding windows, adapters, quantized weights and GGUF are unsupported.
- Use up to 17 parts including the controller, bounded by the decoder layer count. Maximum dimensions are 128 layers, width 8192, 128 heads, intermediate width 65536 and vocabulary size 262144.
- The input context is capped at 256 tokens or the checkpoint's smaller limit. Generate 1 to 64 new tokens. Keep the prompt plus all but the last generated token within the context limit.
- Each stage checks its local weight file against its saved checksum. Keep that metadata with its original file. Use trusted checkpoint sources and transfer channels. The worker accepts inference only for the stage its operator loaded.
- This is forward inference. For training a small classifier over numeric data, see [training](GUIDE.md#training).
