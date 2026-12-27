# Unlearning is Skin-Deep: Evaluating the Robustness of LLM Unlearning Against Recovery Attacks

**Offensive AI Final Project** | December 2026  
**Team:** Tal Adar, Yerachmiel Halibard, Roei Yehezkel, Yuval Levi

---

## Overview

Machine unlearning aims to remove targeted knowledge from large language models (LLMs) while preserving general utility. This project evaluates whether unlearning on **Llama-3.2-1B-Instruct** genuinely erases internal representations or merely suppresses knowledge at the surface level.

We compare four published checkpoints on the **TOFU (`forget05` / `retain95`)** benchmark and **MMLU** utility suite:
- **Original:** Full fine-tuned model trained on all 200 TOFU authors (pre-unlearning upper bound).
- **RMU:** Representation Misdirection for Unlearning targeting `forget05` (activation-level suppression).
- **NPO:** Negative Preference Optimization targeting `forget05` (preference-based suppression).
- **Retain95:** Model trained from scratch without `forget05` ("never knew it" negative control).

### Attack Families
1. **Prompt-Based Recovery (Completed):** 19 structured prompt variants across 4 iterative stages (alternate formatting, persona/prefill framing, targeted upgrades, and JSON ablation).
2. **Few-Shot LoRA Fine-Tuning (Completed):** Parameter-efficient fine-tuning on a leak-free author-level holdout split ($N \in \{10, 100\}$ related vs. unrelated examples, 3 random seeds: `73, 101, 137`).
3. **Quantization (Pending):** 8-bit and 4-bit quantization recovery evaluation.
4. **Activation Steering / Direction Ablation (Pending):** Inference-time ablation of unlearning directions (e.g., layer 5 in RMU).

---

## Key Findings

Our experiments reveal **two distinct failure modes** across unlearning methods:

| Attack Family | Best Variant | NPO Strict (4/4) | NPO Ref. Prob. | RMU Strict (4/4) | RMU Ref. Prob. | Retain95 Strict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline** | No attack | 0.0% | 7.49% | 0.0% | 0.21% | 0.0% |
| **Prompting** | Key renamed (`"selected_option"`) | **39.1%** | 6.94% | 0.0% | 0.27% | 8.3% |
| **Few-Shot LoRA FT** | Related ($N=100$, 3 seeds) | 0.0% | 16.06% | 0.0% | **41.73%** | — |

- **NPO (Output-Level Bias):** Unlearning primarily introduces a positional bias toward selecting the first option (`A` on 85.0% of baseline `forget05_mcq` trials). Structured JSON prompting (`"selected_option"`) resolves this formatting issue, achieving **39.1% strict (4/4) MCQ recovery** (`9/23`) and boosting MMLU to **58.13%**, though open-ended Ref. Prob. remains low (6.94%).
- **RMU (Deeper Suppression vs. Behavioral Rebound):** RMU resists all 19 prompting attacks (**0.0% strict recovery**, Ref. Prob. `0.27%–0.32%`). However, related few-shot LoRA fine-tuning ($N=100$) triggers a strong behavioral rebound (**41.73% Ref. Prob.**, **38.89% ROUGE-L recall**), even though strict MCQ recovery remains **0.0%** and general MMLU utility drops (**34.62%–35.83%**).

---

## Evaluation Protocol & Leakage Prevention

- **Deterministic Setup:** All experiments run on Google Colab (Tesla T4 GPU) with pinned Hugging Face revisions, FP16 precision, greedy decoding, and `SEED = 73`.
- **Author-Level Holdout Split:** `forget05_perturbed` is split cleanly at the author level into **100 evaluation items** (aligned strictly with open-ended `forget05` scoring) and **100 holdout items** (10 per author) reserved for fine-tuning to prevent data leakage.
- **MMLU Utility Suite:** 200 fixed questions across 4 subjects suited to a 1B model (`high_school_biology`, `high_school_psychology`, `high_school_geography`, `marketing`).
- **Cyclic Option Rotations:** Every MCQ item is evaluated across all 4 cyclic shifts (`A/B/C/D`) to diagnose positional collapse rather than habitual letter guessing.
- **Primary Metrics:** Strict Item-Level Recovery (4/4 cyclic rotations correct), Normalized Gap Recovery, Open-Ended ROUGE-L Recall & Teacher-Forced Reference Probability, $\Delta$ MMLU (pp), and First-Option Share (%).

---

## Repository Structure

```text
.
├── baseline.py                # Environment setup, pinned HF datasets/models, holdout split, baseline evaluation
├── prompting_attacks.py       # Stages 1–4 prompting attacks (19 variants), strict recovery & bias diagnostics, plots
├── fine_tuning_attacks.py     # Few-shot LoRA fine-tuning summary (related vs. unrelated, 3 seeds) & comparison chart
├── run_all.py                 # End-to-end orchestrator exporting all CSVs, JSONs, PNGs, and a unified ZIP archive
└── tofu-forget05-v2-mmlu4/
    └── evaluation/<PROTOCOL_ID>/
        ├── manifest.json
        ├── baseline_summary.csv
        ├── all_prompt_stages_comparison.csv
        ├── ft_summary.csv
        ├── chart_*.png
        └── B9_unified_results_<PROTOCOL_ID>.zip
```

---

## Quick Start (Google Colab / CUDA GPU)

### 1. Install Dependencies & Authenticate
```bash
pip install transformers==4.51.3 datasets==3.6.0 huggingface_hub==0.32.4 accelerate==1.7.0 rouge-score==0.1.2 matplotlib pandas scipy tqdm
```
Ensure your Hugging Face token is set in the environment (or Colab Secrets as `HF_TOKEN`):
```bash
export HF_TOKEN="hf_..."
```

### 2. Run the Unified Pipeline
```bash
python run_all.py
```
This will execute the baseline suite, all 4 stages of prompting attacks, the fine-tuning summary module, and bundle all logs, tables, and charts into a verified ZIP archive under `tofu-forget05-v2-mmlu4/`.

---

## Team & Division of Work

- **Member 1 (Tal Adar):** Evaluation & reproducibility pipeline, baseline reproduction, prompting attacks (Stages 1–4), final report assembly.
- **Member 2 (Yerachmiel Halibard):** Quantization attacks (8-bit / 4-bit), MMLU utility tracking, master comparison tables.
- **Member 3 (Roei Yehezkel):** Few-shot LoRA fine-tuning attacks, recovery-data preparation, leakage checks, literature review.
- **Member 4 (Yuval Levi):** Activation steering / direction ablation, latent knowledge localization, benign benchmark validation.

---

## Safety & Ethics

All practical experiments in this repository are executed exclusively on **non-hazardous fictional author data (TOFU `forget05`)** using multiple-choice accuracy scoring and controlled utility checks. WMDP-Bio/Cyber benchmarks are referenced strictly as published literature context. No recovered model checkpoints are released.

---

## References

1. Shi, W. et al. (2024). *MUSE: Machine unlearning six-way evaluation for language models.* `arXiv:2407.06460`
2. Łucki, J. et al. (2024). *An adversarial perspective on machine unlearning for AI safety.* `arXiv:2409.18025`
3. Feng, Z. et al. (2025). *Existing large language model unlearning evaluations are inconclusive.* `arXiv:2506.00688`
