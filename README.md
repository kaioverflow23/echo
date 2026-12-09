# ECHO: Error-Bounded Climate Data Compression via Position-Wise Lorenzo Coefficient Learning

## Environment

Use Linux with an NVIDIA CUDA GPU. The Conda environment includes Python 3.8, PyTorch 1.13.1, CUDA 11.6, Triton 2.0, and the C++17 and Zstd dependencies of the entropy coder.

```bash
conda env create -f environments/echo.yml
conda activate echo
cmake -S coder -B build/coder -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$CONDA_PREFIX"
cmake --build build/coder --parallel
export ECHO_CODER_LIBRARY="$PWD/build/coder/libecho_coder.so"
```

## Training

Set `DATA_ROOT` to a prepared ERA5 tensor directory. Store one little-endian FP32 field per timestamp as `VARIABLE/YYYY/MM/YYYYMMDDHH.fp32`. In `metadata.json`, describe each variable under `variables` with `output_dtype`, `tensor_shape`, `tensor_dims`, `source_dims`, `source_shape`, and `pressure_levels_hpa` in the stored level order. Use `[9, 128, 256]` for `era5-low` and `[37, 721, 1440]` for `era5-high`.

```bash
export DATA_ROOT='<your ERA5 tensor directory>'
DATASET=era5-low
BATCH_SIZE=64
EPOCHS=50
export ECHO_EXP_ROOT="$PWD/artifacts/$DATASET"

for VAR in u q t z; do
  python train.py --dataset "$DATASET" --data-root "$DATA_ROOT" --var-name "$VAR" \
    --ablation pw --loss rate --batch-size "$BATCH_SIZE" --epochs "$EPOCHS" \
    --standard-regularization 0 --smoothness-regularization 0
done
```

For `era5-high`, use batch size 4 and 20 epochs. For the ablations, train the corresponding combinations of `--ablation baseline` (shared coefficients) or `pw`, and `--loss mse`, `rate`, or `nll`. The ablation evaluator also runs classical Lorenzo. It calls the `rate` training objective `rate_proxy`.

## Experiments

Training, compression-ratio evaluation, and ablations accept `--dataset era5-low` or `--dataset era5-high`. Pass the corresponding tensor directory via `--data-root` and use checkpoints trained on the same resolution. The histogram and the two sweeps shown here use ERA5-Low. Replace `u` with the desired variable and use its absolute error bound for the histogram experiment.

| Experiment | Script |
| --- | --- |
| Compression-ratio evaluation | `evaluation/compress.py` |
| Predictor and loss ablations | `exps/exp_ablations.py` |
| Prediction bins and symbol frequencies for ECHO and Lorenzo | `exps/exp_histogram_vs_lorenzo.py` |
| Throughput versus batch size | `exps/exp_metrics_vs_batch.py` |
| Compression metrics versus error bound | `exps/exp_metrics_vs_alpha.py` |

```bash
python evaluation/compress.py --dataset "$DATASET" --data-root "$DATA_ROOT" \
  --var-name u --manifest MANIFEST.json --checkpoint CHECKPOINT.ckpt
python exps/exp_ablations.py --dataset "$DATASET" --data-root "$DATA_ROOT" \
  --var-name u --structures pw --losses rate_proxy --batch-size "$BATCH_SIZE"
python exps/exp_histogram_vs_lorenzo.py --dataset "$DATASET" --data-root "$DATA_ROOT" \
  --var-name u --timestamp 2023010100 --error-bound 0.05
python exps/exp_metrics_vs_batch.py --dataset "$DATASET" --data-root "$DATA_ROOT" \
  --vars u q t z --batch-sizes 1 2 4 8 16 32 64 128 256 512 1024
python exps/exp_metrics_vs_alpha.py --dataset "$DATASET" --data-root "$DATA_ROOT" \
  --vars u q t z --batch-size "$BATCH_SIZE"
```

Use the training outputs for `MANIFEST.json` and `CHECKPOINT.ckpt`. For the ablation matrix, use `--structures baseline pw --losses mse rate_proxy nll` after training those combinations. The distribution experiment writes `statistics.json`, `prediction_bins.csv`, and `symbol_frequencies.csv`.
