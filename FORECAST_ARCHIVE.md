# Forecast archive transport note

The original release's `results/series/predictions_main.npz` is stored as four lossless binary chunks because the upload connection rejected the single large file. All original bytes are preserved; no forecasts or research results were changed.

From the repository root, run:

```bash
python scripts/restore_forecasts.py
```

The script verifies each chunk and the reconstructed archive using the SHA-256 manifest in `results/series/`. The original research notebooks, code, tables and other files are unchanged. The offline `python scripts/verify_results.py` checks do not require restoring this forecast archive.
