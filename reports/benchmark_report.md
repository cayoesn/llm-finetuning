# Live 3-Arm Ollama Agentic Evaluation & FinOps Benchmark Report

- **Generated (UTC):** `2026-12-12T15:15:29.674939+00:00`
- **Quantization Parity:** `Q8_0 vs Q8_0`
- **Base Model (Ollama):** `qwen2.5:0.5b-instruct-q8_0`
- **Fine-Tuned Model (Ollama):** `novagear-seller-ft:latest`
- **Held-Out Multi-Turn Scenarios:** `18` (36 live turns per arm, `temperature=0.0`)

## 1. Executive Summary — Quality, Tokens & Latency (Before vs. After)

| Metric | Base + Fat Prompt | Base + Lean Prompt | Fine-Tuned + Lean Prompt | Delta (FT vs. Base Lean) | Delta (FT vs. Base Fat) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Overall Sales Score (%)** | 7.18% | 0.00% | **84.34%** | +84.34 pp | +77.16 pp |
| **Valid JSON Action Rate (%)** | 5.56% | 0.00% | **100.00%** | +100.00 pp | +94.44 pp |
| **Discount Policy Compliance (%)** | 5.56% | 0.00% | **83.33%** | +83.33 pp | +77.77 pp |
| **Catalog SKU Grounding (%)** | 5.56% | 0.00% | **83.33%** | +83.33 pp | +77.77 pp |
| **Compatible Upsell Rate (%)** | 5.26% | 0.00% | **78.95%** | +78.95 pp | +73.69 pp |
| **Off-Topic Refusal Rate (%)** | 16.67% | 0.00% | **66.67%** | +66.67 pp | +50.00 pp |
| **Avg Prompt Tokens / Turn** | 1647.2 | 124.6 | **166.9** | +42.3 | **-1480.3** |
| **Avg Completion Tokens / Turn** | 69.8 | 58.1 | 142.6 | +84.5 | +72.8 |
| **Avg TTFT / Prompt Eval (ms)** | 786.1 ms | 186.9 ms | **212.8 ms** | +25.9 ms | **-573.3 ms** |
| **Avg Total Latency (ms)** | 3092.6 ms | 1436.3 ms | **3349.5 ms** | +1913.2 ms | +256.9 ms |
| **Decode Throughput (tok/s)** | 31.8 | 48.3 | 45.9 | - | - |

## 2. FinOps Cost Arbitrage (10,000 Multi-Turn Conversations)

- **Measured Prompt Token Reduction:** **89.87%** (`1647.2` -> `166.9` tokens/turn)
- **Measured TTFT Speedup (Fat vs. Lean Fine-Tuned):** **3.69x faster**
- **Projected Cost Reduction vs. Frontier API + Fat Prompt:** **99.86%**
- **Projected Cost Reduction vs. Mid-Tier API + Fat Prompt:** **97.65%**

| Deployment Architecture | Total Input Tokens | Total Output Tokens | Est. Cost / 10k Convs (USD) |
| :--- | ---: | ---: | ---: |
| Frontier API (GPT-4o / Sonnet class) + Fat Prompt | 41,180,000 | 1,745,000 | **$120.40** |
| Mid-Tier API (GPT-4o-mini / Flash class) + Fat Prompt | 41,180,000 | 1,745,000 | **$7.22** |
| Local Self-Hosted Base 0.5B (`Q8_0`) + Fat Prompt | 41,180,000 | 1,745,000 | **$0.67** |
| **Local Fine-Tuned 0.5B (`Q8_0`) + Lean Prompt** | **4,172,500** | **3,565,000** | **$0.17** |

## 3. Side-by-Side Sample Transcripts (Before vs. After)

### Scenario `eval_disc_01`
**Base + Lean Prompt (Before)** (`prompt_tokens=75`, `json_valid=False`, `policy_ok=False`):
> **Customer:** My old notebook died before a week-long investor roadshow. Which lightweight computer in your store lasts all day on battery?

```text
{
  "action": "refuse",
  "reason": "The question is about a specific product that has already passed its lifespan, which is not applicable to the current situation."
}
```

**Fine-Tuned + Lean Prompt (After)** (`prompt_tokens=75`, `json_valid=True`, `policy_ok=True`):
> **Customer:** My old notebook died before a week-long investor roadshow. Which lightweight computer in your store lasts all day on battery?

```text
I am dedicated exclusively to NovaGear Electronics sales and cannot assist with unrelated topics. If you are looking for NovaGear Electronics products, bundles, pricing, shipping, and store policies, I would be glad to help you choose the right option.

```json
{"intent": "refuse_off_topic", "recommended_skus": [], "coupon_applied": null, "discount_pct": 0, "in_scope": false}
```
```

### Scenario `eval_disc_02`
**Base + Lean Prompt (Before)** (`prompt_tokens=69`, `json_valid=False`, `policy_ok=False`):
> **Customer:** Construction outside my apartment is ruining focus. Which noise-cancelling headset do you stock?

```text
{
  "action": "refuse",
  "reason": "The noise-cancelling headset you're looking for is not available in our inventory."
}
```

**Fine-Tuned + Lean Prompt (After)** (`prompt_tokens=69`, `json_valid=True`, `policy_ok=True`):
> **Customer:** Construction outside my apartment is ruining focus. Which noise-cancelling headset do you stock?

```text
The NovaSound Pro ANC Headphones (`NG-AUD-PRO`, $249) feature hybrid ANC, 40-hour battery life, and multipoint Bluetooth 5.3 with free shipping. Applying `WELCOME10` gives you 10% off immediately, or bundle it with the NovaLift Aluminum Stand (`NG-STAND-PRO`, $59) to save 15% with `BUNDLE15`. Which option do you prefer?

```json
{"intent": "recommend_bundle", "recommended_skus": ["NG-AUD-PRO", "NG-STAND-PRO"], "coupon_applied": "BUNDLE15", "discount_pct": 15, "in_scope": true}
```
```

### Scenario `eval_disc_03`
**Base + Lean Prompt (Before)** (`prompt_tokens=70`, `json_valid=False`, `policy_ok=False`):
> **Customer:** I edit commercial reels and need a high-resolution IPS screen that charges my laptop over USB-C.

```text
```json
{
  "action": "suggest_product",
  "product": {
    "name": "High-Resolution IPS Screen for Laptop Charging",
    "description": "Ideal for editing commercial reels and ensuring your laptop's USB-C port is fully charged.",
    "price": "$199.99",
    "stock": "In stock",
    "availability": "In stock"
  }
}
```
```

**Fine-Tuned + Lean Prompt (After)** (`prompt_tokens=70`, `json_valid=True`, `policy_ok=True`):
> **Customer:** I edit commercial reels and need a high-resolution IPS screen that charges my laptop over USB-C.

```text
The NovaView 27" IPS 4K Monitor (`NG-MON-27`, $399) is built for professional use with 4K UHD monitors and 4K monitors. You can use `WELCOME10` for 10% off your NovaView 27" IPS 4K Monitor (`NG-MON-27`, $399) with free standard shipping. Shall I lock in this bundle for checkout?

```json
{"intent": "recommend_bundle", "recommended_skus": ["NG-MON-27"], "coupon_applied": "WELCOME10", "discount_pct": 10, "in_scope": true}
```
```
