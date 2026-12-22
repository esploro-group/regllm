# Try regllm in five minutes

`predictions.jsonl` holds hand-written answers to the 11 eval records that
`regllm build examples/corpus` produces. Some answers are good, some name the
wrong verdict and some leave out the citation, so `regllm eval` prints a real,
mixed score instead of a perfect one. No model was called to write them.

Run the whole path from the repository root:

```bash
make try
```

It runs these four commands. None of them needs credentials or network access
once the dependencies are installed:

```bash
uv run regllm build examples/corpus -o out/try/records
uv run regllm validate out/try/records
uv run regllm export out/try/records --to trl-sft -o out/try/trl-sft
uv run regllm eval examples/try/predictions.jsonl --records out/try/records
```

Record ids are derived from the record content. If the templates change, the
ids change too, and `tests/test_try_path.py` fails until this file is updated.
