# VeriFlow Agentic LLMOps: Rejection-Sampled LoRA, AST Security Sandbox & Entropy-Gated Routing

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![PEFT LoRA](https://img.shields.io/badge/Fine--Tuning-RFT%20LoRA-ff6f00.svg)](https://github.com/huggingface/peft)
[![FastAPI](https://img.shields.io/badge/API-FastAPI%20%2B%20SQLite-009688.svg)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/Deploy-Docker%20Compose-2496ED.svg)](docker-compose.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An end-to-end **Agentic LLMOps & Self-Training System** that combines **Rejection-Sampled Fine-Tuning (RFT-LoRA)** on `Qwen/Qwen2.5-1.5B-Instruct`, an **AST-validated Python security sandbox** with trace-guided self-repair, **token-entropy selective escalation** ($AUROC = 0.8637$), and a containerized **FastAPI microservice with SQLite telemetry**.

---

## 1. System Architecture

```text
[Incoming Problem] ──► [RFT-LoRA Qwen2.5-1.5B Agent] ──► [Token Entropy Monitor]
                                  │                                │
                                  ▼                                │
                    [AST Security Sandbox]                         │
                    (Blocks imports/dunders, 2s timeout)           │
                         │               │                         │
                  (Valid Exec)     (Runtime Error)                 │
                         │               ▼                         │
                         │    [1-Step Self-Repair]                 │
                         └───────┬───────┘                         │
                                 ▼                                 ▼
                [Entropy Gate: H <= tau ?] ──(No)──► [Escalate to Frontier/Human]
                                 │ (Yes: 84% Acc @ 50% Cov)
                                 ▼
              [FastAPI /solve + SQLite Telemetry Store (/metrics)]
```

---

## 2. Experimental Results & Statistical Analysis (`GSM8K`, $N = 100$)

Rejection sampling over $160$ training problems mined **$77$ verified executable trajectories**. Training a rank-$16$ LoRA adapter (`4.36M` trainable params, `0.2815%` of base model) for 3 epochs reduced training loss from `0.1614` $\rightarrow$ `0.0553`.

![VeriFlow Agentic LLMOps Benchmark](assets/veriflow_agentic_llmops_benchmark.png)

### Table 1: 4-Stage RFT-LoRA & Sandboxed Execution Ablation

| System Variant | Accuracy (%) | 95% Bootstrap CI | Code Exec Valid (%) | Mean Token Entropy | Avg Tokens | P50 Latency (ms) | P95 Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Base Zero-Shot (Direct CoT)` | 31.0 | `[22.0, 40.0]` | 0.0 | 0.5908 | **78.2** | **510.2** | **525.4** |
| `Base Zero-Shot + AST Sandbox` | 43.0 | `[33.0, 53.0]` | 56.0 | 0.5049 | 128.7 | 513.3 | 521.8 |
| **`RFT-LoRA + AST Sandbox`** | **58.0** | `[48.0, 67.0]` | 69.0 | **0.1882** | 128.8 | 786.7 | 808.0 |
| `RFT-LoRA + Sandbox + Self-Repair` | **59.0** | `[49.0, 68.0]` | **71.0** | 0.1882 | 178.3 | 793.6 | 1622.7 |

### Table 2: Paired Exact McNemar's Significance Tests

| Comparison (A vs. B) | A-Only ($n_{10}$) | B-Only ($n_{01}$) | Discordant | Exact $p$-value | Significant ($\alpha=0.05$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `DirectCoT` vs. `BaseSandbox` | 13 | 25 | 38 | `0.072951` | No |
| **`BaseSandbox` vs. `RFT_LoRA`** | **5** | **20** | **25** | **`0.004077`** | **Yes** |
| `RFT_LoRA` vs. `SelfRepair` | 0 | 1 | 1 | `1.000000` | No |

### Table 3: Risk-Coverage Selective Prediction via Predictive Token Entropy (`AUROC = 0.8637`)

| Automated Coverage (%) | Entropy Cutoff ($\tau$) | Selective Accuracy (%) | Escalated to Frontier/Human (%) |
| :---: | :---: | :---: | :---: |
| **50.0%** | `0.1572` | **84.00%** | 50.0% |
| **60.0%** | `0.1862` | **81.67%** | 40.0% |
| **70.0%** | `0.2188` | **77.14%** | 30.0% |
| 80.0% | `0.2542` | 71.25% | 20.0% |
| 90.0% | `0.3045` | 64.44% | 10.0% |
| 100.0% | `0.5808` | 58.00% | 0.0% |

### Table 4: Entropy-Gated Cascade Routing Trade-Off (`Direct CoT` $\rightarrow$ `RFT-LoRA`)

| Routing Policy | Escalation Rate (%) | Accuracy (%) | Avg Tokens | P50 Latency (ms) | P95 Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Always RFT-LoRA Sandbox`** | 100.0% | **58.0%** | 128.8 | 786.7 | 808.0 |
| `Cascade (tau=0.36)` | 75.0% | 57.0% | 176.7 | 1281.1 | 1311.8 |
| `Cascade (tau=0.51)` | 50.0% | 51.0% | 144.9 | 1260.3 | 1311.8 |
| `Cascade (tau=0.73)` | 25.0% | 40.0% | 112.7 | 510.2 | 1311.8 |
| `Always Fast Direct CoT` | 0.0% | 31.0% | **78.2** | **510.2** | **525.4** |

---

## 3. Key Research & Engineering Findings

1. **Rejection-Sampled LoRA Delivers Statistically Significant Gains (+27 pts, $p = 0.0041$):** Fine-tuning only `0.28%` of `Qwen2.5-1.5B` weights on 77 sandbox-verified Python trajectories boosted GSM8K accuracy from **31.0%** (`Direct CoT`) and **43.0%** (`Base + Sandbox`) to **58.0%**, lifting valid executable code rate from `56.0%` $\rightarrow$ `69.0%` and cutting mean token entropy from `0.5908` $\rightarrow$ `0.1882`.
2. **Predictive Token Entropy Enables Reliable Selective Escalation ($AUROC = 0.8637$):** Mean token entropy after RFT-LoRA strongly separates correct from incorrect runs (`AUROC = 0.8637` vs. `0.7765` for Direct CoT). Routing the lowest-entropy 50% of queries autonomously pushes accuracy to **84.0%** (**77.14%** at 70% coverage) while flagging high-entropy cases for frontier-model or human review.
3. **Quantifying the "Double-Generation Cascade Tax":** Cascading from a weak fast tier (`Direct CoT`) to `RFT-LoRA` at 50–75% escalation rates incurred higher token cost (`144.9–176.7` vs. `128.8`) and higher latency (`1260–1281 ms` vs. `786.7 ms`) than single-pass `RFT-LoRA`. Similarly, blind self-repair doubled P95 tail latency (`808 ms` $\rightarrow$ `1622.7 ms`) for a `+1%` gain—proving that single-pass RFT-LoRA with entropy-gated escalation dominates the compute-accuracy Pareto frontier.

---

## 4. Quickstart: Docker Compose, FastAPI & Security Tests

### Launch Containerized Agentic API
```bash
git clone [https://github.com/MirpouryaRezaeisani/veriflow-agentic-llmops.git](https://github.com/MirpouryaRezaeisani/veriflow-agentic-llmops.git)
cd veriflow-agentic-llmops
docker-compose up --build -d

# Solve a quantitative problem via RFT-LoRA + AST Sandbox
curl -X POST "http://localhost:8000/solve" \
  -H "Content-Type: application/json" \
  -d '{"problem": "A store sells 6 notebooks at 4 dollars each and applies a 5 dollar discount. What is the final cost?", "enable_self_repair": true}'

# Audit the AST security sandbox directly (blocks malicious imports/dunders)
curl -X POST "http://localhost:8000/sandbox/execute" \
  -H "Content-Type: application/json" \
  -d '{"code": "import os\nresult = 1"}'

# Inspect persistent SQLite LLMOps telemetry
curl http://localhost:8000/metrics
```

### Run Automated Security & Integration Tests
```bash
pip install fastapi uvicorn pydantic numpy pyyaml pytest httpx
PYTHONPATH=. pytest -v
```
