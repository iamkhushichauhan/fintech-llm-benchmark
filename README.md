# Fintech LLM Evaluation, LoRA Fine-Tuning & Cost-Latency Benchmark

Reproducible evaluation suite comparing zero-shot **FinBERT** (`ProsusAI/finbert`) against a **LoRA (`r=8`)** adapter on a stratified fintech sentiment split (`train`/`val`/`test`), built for latency- and cost-aware ML systems.

## What's Included
- `fintech_llm_benchmark.ipynb` — End-to-end Google Colab (Tesla T4) workflow: stratified split, zero-shot baseline, LoRA fine-tuning, 1,000-sample bootstrap 95% CIs, length-bucket slice analysis, and CUDA-synchronized p50/p95 timing.
- `benchmark_tradeoff.png` — Side-by-side Macro-F1 and tail-latency (p95) comparison.
- `benchmark_results.json` — Machine-readable benchmark table and indicative cost-per-1k-request estimates.

## Results Summary
Paste the Markdown table printed by Cell 7 here, along with your observed `neutral` recall shift after LoRA.

## Methodology Notes
- **Evaluation metric:** Macro-F1 with 1,000-sample bootstrap 95% confidence intervals.
- **Latency:** Single-request (`batch=1`), CUDA-synchronized timings after warmup on a Tesla T4.
- **Costs:** Indicative serverless/API estimates for model-selection trade-offs, not live billing logs.
