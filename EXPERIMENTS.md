# Shakespeare CPU Experiment

This checkout includes a CPU-focused Shakespeare character model workflow that is easier to rerun on laptops and captures the training curve as a small SVG artifact.

## What changed

- `train.py` and `sample.py` now default to `float32` when CUDA is unavailable, so CPU runs no longer need an extra `--dtype=float32` override.
- The training script uses the modern `torch.amp.GradScaler(...)` API and only enables CUDA-specific settings when CUDA is actually present.
- A tuned CPU preset lives in `config/train_shakespeare_char_cpu_tuned.py`.
- `scripts/plot_loss_curve.py` turns `step ... train loss ... val loss ...` log lines into a tiny TSV + SVG pair.

## Tuned CPU preset

Use the new preset in `config/train_shakespeare_char_cpu_tuned.py`:

```sh
python train.py config/train_shakespeare_char_cpu_tuned.py
```

This preset keeps the run CPU-only, disables `torch.compile`, defaults to `float32`, increases context length to 128, and uses a larger 6-layer / 6-head / 192-embedding model than the minimal README CPU example.

## Result summary

Compared with the earlier 4-layer / 4-head / 128-embedding CPU run:

- baseline CPU checkpoint: `val loss 1.8857` at step `2000`
- tuned CPU checkpoint: `val loss 1.5882` at step `4000`

That tuned run cut validation loss by `0.2975` while preserving a CPU-only workflow.

## Plotting the curve

After training, render the periodic evaluation checkpoints from a log file:

```sh
python scripts/plot_loss_curve.py logs/train.log \
  --tsv artifacts/shakespeare_char_cpu_tuned_loss.tsv \
  --svg artifacts/shakespeare_char_cpu_tuned_loss.svg \
  --title "nanoGPT Shakespeare-char tuned CPU loss"
```

## Current tracked artifacts

- `artifacts/shakespeare_char_cpu_tuned_loss.tsv`
- `artifacts/shakespeare_char_cpu_tuned_loss.svg`
- `artifacts/shakespeare_char_cpu_tuned_samples.txt`
