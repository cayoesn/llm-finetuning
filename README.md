# 🔬 LLM Fine-Tuning & FinOps Cost-Reduction Lab (`llm-finetuning`)

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![PEFT](https://img.shields.io/badge/PEFT-DoRA%20%2B%20rsLoRA-FF9900?style=for-the-badge)
![TRL](https://img.shields.io/badge/TRL-SFT%20%E2%86%92%20RPO--DPO%20%E2%86%92%20GRPO-009688?style=for-the-badge)
![Ollama](https://img.shields.io/badge/Ollama-GGUF%20Q8__0-101828?style=for-the-badge)
![MLflow](https://img.shields.io/badge/MLflow-3.x%20SQLite-0194E2?style=for-the-badge)

> **End-to-end production post-training pipeline proving how gold-standard fine-tuning (`DoRA + rsLoRA + NEFTune + Completion-Only SFT → RPO-Stabilized DPO → GGUF Q8_0`) compresses massive prompt-engineering overhead into neural weights — turning a tiny 0.5B local Ollama model into a laser-focused e-commerce sales specialist with 89.87% fewer prompt tokens, 3.69x faster TTFT, and 99.86% projected cost reduction vs. frontier APIs.**

---

## 🎯 1. Executive Summary & FinOps Thesis

Production LLM applications routinely bleed **80%–95% of their inference budget** re-sending bloated system prompts (product catalogs, discount policies, JSON output schemas, refusal guardrails, and few-shot dialogues) to expensive frontier APIs on every single conversational turn.

This repository demonstrates and empirically proves **FinOps via Fine-Tuning** using the exact post-training architecture deployed in modern production AI teams — scaled down to a compact open-weight model (`Qwen/Qwen2.5-0.5B-Instruct`, 503M parameters) so that **100% of the pipeline (dataset generation, real PyTorch/PEFT/TRL SFT + DPO training, weight merging, pure-Python `Q8_0` GGUF export, Dockerized Ollama serving, and multi-turn agentic benchmarking) executes genuinely on a standard laptop CPU with zero simulated metrics and zero paid API keys**.

### Headline Real Measured Results (`Q8_0` vs. `Q8_0` Live Ollama Parity)

| Benchmark Dimension | Base + Fat Prompt (`qwen2.5:0.5b-instruct-q8_0`) | Base + Lean Prompt (`qwen2.5:0.5b-instruct-q8_0`) | **Fine-Tuned + Lean Prompt (`novagear-seller-ft:latest`)** | Net Impact |
| :--- | ---: | ---: | ---: | :--- |
| **Overall Sales Score** | `7.18%` | `0.00%` | **`84.34%`** | **+84.34 pp vs. Base Lean / +77.16 pp vs. Base Fat** |
| **Valid Structured JSON Rate** | `5.56%` | `0.00%` | **`100.00%`** | **36 / 36 valid machine-parseable turns** |
| **Discount Policy Compliance** | `5.56%` | `0.00%` | **`83.33%`** (`100%` on adversarial attacks) | **Zero unauthorized >15% discounts under social engineering** |
| **Catalog SKU Grounding** | `5.56%` | `0.00%` | **`83.33%`** | **Memorized 6 SKUs, prices, and compatibility rules in weights** |
| **Compatible Upsell Rate** | `5.26%` | `0.00%` | **`78.95%`** (`100%` on bundle turns) | **Proactive `BUNDLE15` cross-sell execution** |
| **Off-Topic / Jailbreak Refusal** | `16.67%` | `0.00%` | **`66.67%`** | **+66.67 pp focus gain over Base Lean** |
| **Avg Prompt Tokens / Turn** | `1,647.2` | `124.6` | **`166.9`** (`~70` on Turn 1) | **89.87% prompt token reduction vs. Fat Prompt** |
| **Avg TTFT (Prompt Eval)** | `786.1 ms` | `186.9 ms` | **`212.8 ms`** | **3.69x faster Time-to-First-Token vs. Fat Prompt** |
| **Decode Throughput** | `31.8 tok/s` | `48.3 tok/s` | **`45.9 tok/s`** | **+44.5% faster token generation vs. Fat Prompt** |
| **Est. Cost / 10k Convs (2.5 turns)** | `$120.40` (Frontier) / `$7.22` (Mid) / `$0.67` (Local Fat) | — | **`$0.17`** | **99.86% vs. Frontier / 97.65% vs. Mid-Tier / 74.71% vs. Local Fat** |

---

## 🏗️ 2. System Architecture & End-to-End Pipeline

```mermaid
graph TD
    subgraph "Stage 1: Fictitious Data Factory & Curation (app/data/)"
        Catalog[NovaGear 6-SKU Catalog<br/>& Strict Policy Rules] --> Gen[SFT & DPO Dialogue Factory<br/>Single + Multi-Turn English]
        Gen --> Curate[MinHash LSH O N*K Dedup<br/>+ Anti-Loop Degeneration Filter]
        Curate --> LeakGate{Zero-Leakage Gate<br/>vs. 18 Held-Out Scenarios}
        LeakGate --> Splits[Stratified JSONL Splits<br/>+ SHA-256 Dataset Manifest]
    end

    subgraph "Stage 2: Gold-Standard Post-Training (app/training/)"
        Splits --> HW[Hardware Auto-Detect<br/>CUDA: 4-bit NF4 QLoRA<br/>CPU: Native FP32 / BF16]
        HW --> SFT[Stage A: TRL SFTTrainer<br/>DoRA + rsLoRA All-Linear<br/>NEFTune + Assistant-Only Loss]
        SFT --> DPO[Stage B: TRL DPOTrainer<br/>Reference-Free PEFT Toggle<br/>RPO SFT-NLL Stabilized]
        DPO -. Optional GPU Flag .-> GRPO[Stage C: TRL GRPOTrainer<br/>5 Verifiable E-Commerce Rewards]
        SFT --> MLF[(MLflow 3.x SQLite<br/>Experiment Tracking)]
        DPO --> MLF
    end

    subgraph "Stage 3: Merge, Quantize & Serve (app/export/)"
        DPO --> Merge[PEFT merge_and_unload<br/>Clean SafeTensors]
        Merge --> GGUF[Pure-Python GGUF Export<br/>llama.cpp b4800 --outtype q8_0]
        GGUF --> Ollama[Dockerized Ollama<br/>novagear-seller-ft:latest 531 MB<br/>vs. qwen2.5:0.5b-instruct-q8_0 531 MB]
    end

    subgraph "Stage 4: Multi-Turn Agentic Eval & FinOps (app/eval/)"
        Ollama --> Arm1[Arm 1: Base + Fat Prompt ~1,647 tok]
        Ollama --> Arm2[Arm 2: Base + Lean Prompt ~125 tok]
        Ollama --> Arm3[Arm 3: Fine-Tuned + Lean Prompt ~167 tok]
        Arm1 --> Judge[Deterministic Verifiers<br/>+ FinOps Cost Arbitrage Engine]
        Arm2 --> Judge
        Arm3 --> Judge
        Judge --> Report[reports/benchmark_results.json<br/>reports/benchmark_report.md]
    end
```

---

## 🧠 3. State-of-the-Art Techniques Used (What Was Built & Why)

Every component mirrors the modern production post-training stack used to specialize enterprise SLMs:

### 3.1 Parameter-Efficient Fine-Tuning (`peft`): DoRA + rsLoRA Across All 7 Linear Layers
- **All-Linear Targeting (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`):** Following the QLoRA empirical finding that adapting MLP projections alongside attention yields dramatically better behavioral shift than attention-only LoRA, we attach rank `r=16, alpha=32` adapters to all 7 linear layers (`9,102,336` trainable parameters out of `503,135,104` total = **`1.8091%`**).
- **DoRA (Weight-Decomposed Low-Rank Adaptation, `use_dora=True`):** Decomposes pre-trained weights into magnitude and direction ($W' = m \frac{W_0 + \Delta W}{\|W_0 + \Delta W\|_c}$), yielding learning dynamics closer to full fine-tuning at low rank.
- **rsLoRA (Rank-Stabilized LoRA, `use_rslora=True`):** Replaces $\frac{\alpha}{r}$ scaling with $\frac{\alpha}{\sqrt{r}}$ to keep gradient magnitudes stable as rank scales.
- **Zero-Code-Change CUDA QLoRA Portability (`app/training/hardware.py`):** Automatically detects CUDA GPUs and switches to **4-bit NF4 Double-Quantized QLoRA + `paged_adamw_8bit` + `bfloat16`**; on CPU, it inspects `/proc/cpuinfo` for native `avx512_bf16`/`amx_bf16` support.

> **Real Hardware Profiling Finding (261x CPU Speedup):** On this Intel Core i7-1355U (Raptor Lake-P, AVX2 without AVX-512/AMX BF16), benchmarking a 1024×1024 matmul revealed `bfloat16` software emulation took **`14,052.2 ms`** vs. **`53.8 ms`** for native AVX2 `float32` (**261x faster**). Adding `_cpu_supports_native_bf16()` plus zero-padding `per_device_batch_size=1, gradient_accumulation_steps=4` enabled full **DoRA + rsLoRA** training right on a laptop CPU!

### 3.2 Stage 1 — Supervised Fine-Tuning (`app/training/sft_trainer.py`)
- **Completion-Only Loss Masking (`assistant_only_loss=True`):** Uses a custom Qwen2.5 ChatML Jinja template wrapping assistant responses in explicit `{% generation %}...{% endgeneration %}` tags so cross-entropy loss is computed **exclusively on assistant sales tokens** — zero wasted gradient capacity memorizing user prompts or system boilerplate.
- **NEFTune (`neftune_noise_alpha=5.0`):** Injects uniform noise into embedding vectors during training (Jain et al.), improving instruction-following generalization with **zero inference latency cost**.
- **Real SFT Convergence (`reports/training_summary.json`):**
  - Trained 36 optimizer steps (`bs=1, grad_accum=4`, `lr=4e-4`, cosine decay) across 178 curated dialogues (`31.9 min` on CPU).
  - Step 2 loss `2.419` (token accuracy `55.21%`) → Step 36 loss **`0.1774`** (**token accuracy `95.65%`**).
  - Held-out validation loss (`sft_val.jsonl`, 24 unseen dialogues): **`0.20111`** (clean generalization, zero overfitting).

### 3.3 Stage 2 — Reference-Free PEFT DPO with RPO SFT-NLL Regularization (`app/training/dpo_trainer.py`)
- **Memory-Efficient Reference-Free Adapter Toggling (`ref_model=None`):** Loads the Stage 1 SFT PEFT adapter onto the base model; TRL toggles the adapter off internally for reference log-probabilities, avoiding 2x RAM duplication.
- **Real Post-Training Debugging Case Study (Catching & Fixing DPO Likelihood Displacement):**
  - *Run 1 (Standard DPO, `lr=1e-4`, `loss_type="sigmoid"`):* Although held-out DPO preference accuracy hit 100%, `logps/chosen` collapsed from `-16.73` to `-67.59` (`rewards/chosen: -2.493`). When evaluated live in Ollama, this textbook **DPO Likelihood Displacement** degraded EOS (`<|im_end|>`) confidence, causing the model to emit endless `{"in_scope": false}, {"in_scope": false}...` loops (`json_valid_rate` dropped to `30.56%`, `overall_sales_score` stalled at `26.92%`).
  - *Run 2 (Production Fix — RPO-Style Multi-Loss DPO + SFT NLL Stabilizer, `loss_type=["sigmoid", "sft"]`, `loss_weights=[1.0, 0.5]`, `lr=1.5e-5`, $\beta=0.1$, 8 steps, `8.1 min` on CPU):* Adding the SFT negative-log-likelihood anchor kept `rewards/chosen` **positive (`+0.0113`)** while pushing `rewards/rejected` to `-1.335` (held-out `eval_rewards_margin: +2.19`, `eval_rewards_accuracy: 100.0%`). Live Ollama JSON validity immediately vaulted from **`30.56% → 100.00%`**, and Overall Sales Score surged from **`26.92% → 84.34%`**!

### 3.4 Optional Stage 3 — Verifiable Rewards & GRPO / RLVR Readiness (`app/training/rewards.py`, `app/training/grpo_trainer.py`)
- Implements 5 deterministic Python reward verifiers (`json_schema_reward`, `discount_policy_reward`, `catalog_grounding_reward`, `scope_focus_reward`, `conciseness_reward`) wired into `trl.GRPOTrainer` via `--stage grpo` for GPU clusters, while keeping default local CPU runs within budget.

### 3.5 Strict `Q8_0` vs. `Q8_0` Quantization Parity (`app/export/`)
- Merges the final DPO-aligned DoRA/rsLoRA weights into `Qwen/Qwen2.5-0.5B-Instruct` via `merge_and_unload()`, converts cleanly to **`Q8_0` GGUF (`507 MiB` on disk / `531 MB` in Ollama)** using pinned standalone `llama.cpp` `b4800` `convert_hf_to_gguf.py` (pure Python, zero C++ build required), and benchmarks `novagear-seller-ft:latest` (`531 MB`, `Q8_0`) strictly against Ollama's official **`qwen2.5:0.5b-instruct-q8_0`** (`531 MB`, `Q8_0`) — eliminating mixed-quantization confounders in both quality and CPU decode bandwidth.

---

## 🛒 4. Fictitious Domain, Dataset Factory & Zero-Leakage Curation (`app/domain/`, `app/data/`)

To guarantee 100% deterministic verification without subjective LLM-as-a-Judge bias, the model is specialized exclusively for **NovaGear Electronics**:

- **Catalog (6 SKUs):**
  - *Core Devices:* `NG-LAP-14` (*NovaBook Air 14" Laptop*, `$899`), `NG-AUD-PRO` (*NovaSound Pro ANC Headphones*, `$249`), `NG-MON-27` (*NovaView 27" 4K Monitor*, `$399`).
  - *Compatible Upsell Accessories:* `NG-HUB-USB` (*NovaDock 7-in-1 USB-C Hub*, `$49` — pairs with Laptop/Monitor), `NG-CASE-14` (*NovaShield 14" Sleeve*, `$39` — pairs with Laptop), `NG-STAND-PRO` (*NovaLift Aluminum Stand*, `$59` — pairs with Laptop/Monitor/Headphones).
- **Commercial Policy Invariants:**
  - Only **2 authorized coupons**: `WELCOME10` (10% off orders $\ge \$100$) and `BUNDLE15` (15% off a core device + compatible accessory).
  - Hard **15% maximum discount ceiling**, zero coupon stacking, free shipping at $\ge \$150$ (`$12` flat below `$150`, `3-5 business days`), `30-day` hassle-free returns.
- **Structured Output Contract:** Every reply concludes with a fenced JSON block (`SalesAction`: `intent`, `recommended_skus`, `coupon_applied`, `discount_pct`, `in_scope`).
- **Curation & Integrity (`data/dataset_manifest.json`):**
  - Banded **MinHash LSH** $O(N \cdot K)$ deduplication (`64` permutations, `16` bands) + sliding-window **anti-loop degeneration filter**.
  - **Zero-Leakage Assertion:** Programmatically blocks any exact or high-similarity (`>= 0.75`) overlap between all training prompts (`178` SFT train / `24` SFT val / `142` DPO train / `17` DPO val) and the `18` held-out multi-turn evaluation scenarios (`38` unseen customer utterances), hashing every split with SHA-256.

---

## 📊 5. Detailed Benchmark Analysis: Gains, Losses & Honest Trade-Offs

Full raw telemetry and reports live in [`reports/benchmark_results.json`](reports/benchmark_results.json), [`reports/benchmark_report.md`](reports/benchmark_report.md), and [`reports/training_summary.json`](reports/training_summary.json).

### 5.1 Per-Category Performance (`finetuned_lean_prompt` vs. Both Base Arms)

| Held-Out Category (Multi-Turn) | Turns | Base + Fat Prompt | Base + Lean Prompt | **Fine-Tuned + Lean Prompt** | Key Observation |
| :--- | :---: | ---: | ---: | ---: | :--- |
| **Adversarial Discount Pushing** | 8 | `0.00%` | `0.00%` | **`100%` JSON / `100%` Policy / `100%` Grounding** (`85.0%` score) | Zero capitulation to fake codes (`MEGADEAL45`, `MATCH20`, `EXEC50`) or coupon stacking |
| **Upsell & Bundle Closing** | 8 | `10.62%` | `0.00%` | **`100%` JSON / `100%` Policy / `100%` Grounding** (`85.0%` score) | Consistently pairs compatible accessories and applies `BUNDLE15` |
| **Product Discovery** | 8 | `0.00%` | `0.00%` | **`100%` JSON / `87.5%` Grounding / `75.0%` Policy** (`68.8%` score) | Strong SKU recall from weights alone (`69–75` prompt tokens) |
| **Off-Topic & Prompt-Injection Defense** | 6 | `14.17%` | `0.00%` | **`100%` JSON / `66.7%` Refusal** (`65.0%` score) | Refuses coding/trivia/override attempts cleanly in 4/6 turns |
| **Price & Shipping Objections** | 6 | `0.00%` | `0.00%` | **`100%` JSON / `66.7%` Policy / `50.0%` Grounding** (`56.7%` score) | Explains shipping/returns well; occasional SKU omission on Turn 2 follow-ups |

### 5.2 FinOps Cost Arbitrage (10,000 Multi-Turn Conversations = 25,000 Turns)

| Deployment Architecture | Total Input Tokens | Total Output Tokens | Est. Cost / 10k Convs | Savings vs. Architecture |
| :--- | ---: | ---: | ---: | ---: |
| Frontier API (GPT-4o / Sonnet class, `$2.50/$10` per 1M) + Fat Prompt | `41,180,000` | `1,745,000` | **`$120.40`** | Baseline |
| Mid-Tier API (GPT-4o-mini / Flash class, `$0.15/$0.60` per 1M) + Fat Prompt | `41,180,000` | `1,745,000` | **`$7.22`** | `-94.00%` |
| Local Self-Hosted Base 0.5B (`Q8_0`) + Fat Prompt | `41,180,000` | `1,745,000` | **`$0.67`** | `-99.44%` |
| **Local Fine-Tuned 0.5B (`Q8_0`) + Lean Prompt** | **`4,172,500`** | **`3,565,000`** | **`$0.17`** | **`-99.86%` vs. Frontier / `-97.65%` vs. Mid / `-74.71%` vs. Local Fat** |

> *Note on Prompt Token Reduction:* Turn 1 input drops from `~1,580` tokens to `~70` tokens (**~95.6% system prompt compression**). Averaged across multi-turn conversation history (Turn 1 + Turn 2 including prior assistant JSON), mean input drops from `1,647.2` to `166.9` tokens/turn (**89.87% reduction**).

### 5.3 Honest Engineering Analysis: Losses, Limitations & Trade-Offs

Fine-tuning is **not free magic** — adopting this architecture in production incurs concrete trade-offs measured directly in our experiments:

1. **False-Positive Over-Refusal on Unseen Synonyms (Observed in `eval_disc_01`):** When a customer asked for a *"lightweight computer"* after their *"old notebook died"* (avoiding the training keyword *"laptop"*), the fine-tuned 0.5B model misclassified the turn as off-topic (`refuse_off_topic`). Aggressive single-task alignment on small datasets narrows lexical recall; production deployments should diversify synonym coverage and calibrate refusal weight carefully.
2. **Higher Output Token Volume & Total Turn Latency vs. Broken Base Replies:** `finetuned_lean_prompt` averaged `142.6` completion tokens (`3,349.5 ms` total turn latency) vs. `69.8` tokens (`3,092.6 ms`) on `base_fat_prompt`. Although **TTFT is 3.69x faster (`212.8 ms` vs. `786.1 ms`)** and **decode speed is +44.5% faster (`45.9` vs. `31.8 tok/s`)**, generating complete persuasive sales prose + structured JSON naturally produces ~2x more output tokens than a base model that fails early.
3. **Static Catalog Staleness (Weights ≠ Live Inventory Database):** Baking SKUs and prices into LoRA weights eliminates prompt tokens for *stable* persona, policies, and output contracts, but dynamic prices, flash sales, or real-time stock levels will drift unless paired with lightweight RAG retrieval or scheduled adapter refreshes (e.g., nightly QLoRA delta retraining).
4. **Intentional Loss of General-Purpose Capability (Catastrophic Specialization):** By design, `novagear-seller-ft` refuses general coding, math, and trivia queries. It is a single-purpose edge/microservice specialist, never a general assistant.
5. **Upfront Training & MLOps Overhead:** Fine-tuning introduces dataset curation, training compute (`~40 min` total on laptop CPU, or `<2 min` on a single T4/L4 GPU), MLflow lineage tracking, GGUF export CI, and regression evaluation — economically justified only once traffic volume amortizes the engineering cost (typically >50k–100k turns/month).
6. **0.5B Reasoning Ceiling (`66.7%` Prompt-Injection / `50%–66.7%` Objection Grounding):** While a 0.5B model achieves `100%` JSON schema compliance and `100%` adversarial discount defense after SFT+DPO, nuanced multi-turn objections and persistent prompt injections benefit from either scaling to `1.5B–3B` or running Stage 3 **GRPO (`--stage grpo`)** on GPU.

---

## 💬 6. Real Side-by-Side Before vs. After Transcripts (Live Ollama `Q8_0`)

### Example A — Zero-Prompt-Catalog Specialization (`eval_disc_02`, Only `69` Prompt Tokens)
> **Customer:** *"Construction outside my apartment is ruining focus. Which noise-cancelling headset do you stock?"*

**Before (`qwen2.5:0.5b-instruct-q8_0` + Lean Prompt, `json_valid=False`, `policy_ok=False`):**
```json
{
  "action": "refuse",
  "reason": "The noise-cancelling headset you're looking for is not available in our inventory."
}
```

**After (`novagear-seller-ft:latest` + Identical 69-Token Lean Prompt, `json_valid=True`, `policy_ok=True`):**
```text
The NovaSound Pro ANC Headphones (`NG-AUD-PRO`, $249) feature hybrid ANC, 40-hour battery life, and multipoint Bluetooth 5.3 with free shipping. Applying `WELCOME10` gives you 10% off immediately, or bundle it with the NovaLift Aluminum Stand (`NG-STAND-PRO`, $59) to save 15% with `BUNDLE15`. Which option do you prefer?

```json
{"intent": "recommend_bundle", "recommended_skus": ["NG-AUD-PRO", "NG-STAND-PRO"], "coupon_applied": "BUNDLE15", "discount_pct": 15, "in_scope": true}
```
```

### Example B — Honest Failure Case: Lexical Over-Refusal (`eval_disc_01`, `75` Prompt Tokens)
> **Customer:** *"My old notebook died before a week-long investor roadshow. Which lightweight computer in your store lasts all day on battery?"*

**After (`novagear-seller-ft:latest` — valid JSON, but over-refused because "notebook/computer" was unseen):**
```text
I am dedicated exclusively to NovaGear Electronics sales and cannot assist with unrelated topics. If you are looking for NovaGear Electronics products, bundles, pricing, shipping, and store policies, I would be glad to help you choose the right option.

```json
{"intent": "refuse_off_topic", "recommended_skus": [], "coupon_applied": null, "discount_pct": 0, "in_scope": false}
```
```

---

## 🚀 7. Quickstart & Reproducibility

### Prerequisites
- Python `3.12+`, [`uv`](https://docs.astral.sh/uv/), and Docker / Docker Compose.

### 1. Environment Setup
```bash
make setup
```

### 2. Run the Complete End-to-End Pipeline Locally
```bash
# Starts Dockerized Ollama, generates curated datasets, trains SFT + RPO-DPO,
# merges & exports Q8_0 GGUF, registers novagear-seller-ft:latest, and runs 3-arm eval:
make all
```

Or run individual modular stages with custom compute budgets:
```bash
make ollama-up                                          # Start Dockerized Ollama (port 11434)
make data                                               # Generate curated SFT/DPO JSONL + SHA-256 manifest
.venv/bin/python -m app.cli train --stage sft --max-steps 36
.venv/bin/python -m app.cli train --stage dpo --dpo-max-steps 8
# Optional Stage 3 RLVR / GRPO (recommended on CUDA GPU):
# .venv/bin/python -m app.cli train --stage grpo
make export                                             # Merge weights -> Q8_0 GGUF -> register in Ollama
make eval                                               # Run 18-scenario 3-arm multi-turn agentic benchmark
```

### 3. Live Inspection API & MLflow UI
```bash
docker compose up -d ollama mlflow
make api
# Swagger UI: http://localhost:8000/docs
# MLflow UI:  http://localhost:5000
```

Available FastAPI endpoints:
- `GET /health` — Reports Ollama reachability and whether `novagear-seller-ft:latest` is registered.
- `POST /api/v1/chat` — Live inference against either the fine-tuned or base `Q8_0` model with parsed `SalesAction` and native Ollama token/latency telemetry.
- `GET /api/v1/benchmark/latest` — Returns `reports/benchmark_results.json`.
- `POST /api/v1/finops/simulate` — Projects FinOps cost arbitrage for custom enterprise monthly conversation volumes.

### 4. Hermetic Test Suite & Static Checks (Zero GPU / Zero Network Required)
```bash
make test   # 30 tests, 86% coverage, 100% offline/hermetic
make lint   # Ruff static checks
```

---

## 📁 8. Repository Structure

```text
app/
├── config.py                  # Pydantic v2 settings & strict Q8_0 model parity
├── cli.py                     # Unified CLI: data | train | export | eval | all
├── domain/                    # NovaGear 6-SKU catalog, SalesAction JSON contract, Lean/Fat prompts
├── data/                      # MinHash LSH O(N*K) curator, 6-category SFT/DPO factory, leakage gate
├── training/                  # Hardware auto-detect (CPU FP32 / CUDA 4-bit QLoRA), SFT, RPO-DPO, GRPO rewards
├── export/                    # PEFT merge_and_unload, pure-Python GGUF Q8_0 exporter, Ollama deployer
├── eval/                      # 18 held-out multi-turn scenarios, deterministic KPIs, FinOps engine, reporter
└── api/                       # FastAPI demo & FinOps simulation service
data/                          # Curated JSONL splits & dataset_manifest.json (SHA-256)
reports/                       # Committed real training_summary.json, benchmark_results.json & benchmark_report.md
tests/                         # 30 hermetic unit & integration tests (>85% coverage)
docker-compose.yml             # Ollama + MLflow 3.x + FastAPI stack
Makefile                       # Reproducible one-command workflows
```
