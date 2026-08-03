# MARBLE-HAR Benchmark

A benchmarking suite for Human Activity Recognition (HAR) on the MARBLE dataset, comparing multiple deep learning architectures under a consistent 5-fold cross-validation protocol.

## Project Structure

```
marble-har/
├── data/                  # Dataset files (not tracked in git)
├── results/               # Per-model result files and CV summary
│   ├── baseline_lstm_results.txt
│   ├── cnnbigru_results.txt
│   ├── cross_validation_summary.txt
│   ├── har_transformer_results.txt
│   ├── mamba_results.txt
│   ├── tranhar_results.txt
│   └── twobranch_results.txt
├── src/
│   ├── baseline_lstm_marble.py
│   ├── cnnbigru_marble.py
│   ├── cross_validate_marble.py
│   ├── har_transformer_marble.py
│   ├── mamba_marble.py
│   ├── preprocess_marble.py
│   ├── tranhar_marble.py
│   └── twobranch_marble.py
└── .gitignore
```

## Models Compared

| Model                 | Description |
|-----------------------|-------------|
| LSTM                  | Baseline recurrent model |
| HAR-Transformer       | Transformer-based architecture for activity recognition |
| TranHAR               | Transformer variant tailored for HAR |
| CNN-BiGRU-Transformer | Hybrid CNN + BiGRU + Transformer model |
| Mamba-HAR             | State-space model (Mamba) adapted for HAR |
| Two-Branch            | Dual-branch architecture combining complementary feature streams |

## Getting Started

1. Place the MARBLE dataset files in `data/`.
2. Run preprocessing:
   ```
   python src/preprocess_marble.py
   ```
3. Train and evaluate an individual model, e.g.:
   ```
   python src/baseline_lstm_marble.py
   ```
4. Run the full 5-fold cross-validation comparison across all models:
   ```
   python src/cross_validate_marble.py
   ```
   Results are written to `results/cross_validation_summary.txt`.

## A Note on Model Comparison

If you're comparing model performance in this repo, please refer to
[`results/cross_validation_summary.txt`](results/cross_validation_summary.txt)
rather than the individual `*_results.txt` files for each model.

**Why:** the individual result files each reflect a single train/test split,
which can make results sensitive to how that particular split happened to
fall. The cross-validation summary aggregates performance across 5 folds,
giving a more stable and trustworthy estimate of how each model generalizes.

### Current 5-Fold Cross-Validation Results

| Model                 | Accuracy          | Weighted F1       |
|-----------------------|-------------------|--------------------|
| LSTM                  | 0.6995 ± 0.0484   | 0.6862 ± 0.0452   |
| HAR-Transformer       | 0.6340 ± 0.0420   | 0.6209 ± 0.0509   |
| TranHAR               | 0.6306 ± 0.0421   | 0.6064 ± 0.0369   |
| CNN-BiGRU-Transformer | 0.6505 ± 0.0478   | 0.6151 ± 0.0451   |
| Mamba-HAR             | 0.6603 ± 0.0461   | 0.6421 ± 0.0484   |
| Two-Branch            | 0.6929 ± 0.0476   | 0.6776 ± 0.0469   |

*(Values are mean ± standard deviation across the 5 folds.)*

Based on these numbers, **LSTM** and **Two-Branch** currently show the strongest average performance, with **LSTM** slightly ahead on both metrics but also carrying the highest variance across folds. **Two-Branch** is a close second and slightly more consistent (lower std dev on Weighted F1), so it's worth treating both as top contenders rather than declaring a single clear winner.

## License

*(Add your license here, e.g. MIT.)*