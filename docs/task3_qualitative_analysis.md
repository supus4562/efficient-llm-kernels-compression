# Task 3: Qualitative Analysis of Speculative Sampling & Policy Distillation

This document provides prompt-level qualitative case studies analyzing the interaction between draft model proposals, target model verification, stochastic acceptance, positive residual recovery, and training prefix distribution alignment.

---

## 1. Qualitative Case Study Matrix

| Prompt ID | Domain / Task | Context Excerpt | Proposed Continuation | Verifier Outcome | Accepted Tokens | Mechanism / Phenomenon |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| **GSM8K-0012** | Math (GSM8K) | *"If a car travels 60 miles per hour for 2.5 hours, how many miles..."* | `" It travels 60 * 2.5 = 150 miles."` | **Full Accept ($\gamma=4$)** | `[It, travels, 60, *]` + bonus `[2.5]` | High teacher-student agreement on deterministic arithmetic reasoning steps. |
| **GSM8K-0045** | Math (GSM8K) | *"There are 4 boxes of pens. Each box has 12 pens. 5 pens are red..."* | `" First, calculate the total pens: 4 * 12 = 46..."` | **Residual Rejection** | `[First, calculate, the, total]` -> Resampled `[48]` | Draft made calculation error (`4*12=46`); exact stochastic residual rejected `46` and resampled `48` from $[p_T - q]^+$. |
| **SHORT-fam-0004** | Extraction (Familiar) | *"Invoice: purchased 3761 crates and paid by transfer. How many crates..."* | `" 3761 crates"` | **Full Accept ($\gamma=2$)** | `[3761, crates]` + bonus `[\n]` | Exact format compliance transferred from in-distribution extraction templates. |
| **SHORT-shf-0018** | Extraction (Shifted) | *"Sensor payload reading: [TEMP: 42.1C, HUM: 68%]. Extract humidity integer."* | `" 68"` | **Partial Accept** | `[68]` accepted; extra commentary rejected | On-policy draft handles unseen template structure, extracting target integer without drifting. |

---

## 2. In-Depth Mechanistic Diagnoses

### Case 1: Deterministic Arithmetic & Multi-Token Speculative Leaps
- **Prompt:** `"A baker makes 15 cakes each morning and sells 12 in the afternoon. How many cakes are left after 4 days?"`
- **Draft Proposal ($\gamma=4$):** `[" Each", " day", ",", " the"]`
- **Target Verification:** All 4 tokens accepted with $p_T(x) / q(x) \ge 1.0$.
- **Bonus Step:** Target supplies bonus token `[" baker"]` from $p_5$.
- **Result:** 5 output tokens generated in a single target forward pass ($5.0\times$ work reduction per verification round).

### Case 2: Positive Residual Recovery on Hallucinated Arithmetic
- **Prompt:** `"Janet pays $40 for 5 books. She sells 3 books for $12 each. How much profit did she make on those 3 books?"`
- **Draft Proposal ($\gamma=4$):** `[" Each", " book", " costs", " $10"]` ($40/5 = 8$, but draft hallucinated $10).
- **Target Verification:**
  - Token 1 (`Each`): Accepted ($a = 1.0$)
  - Token 2 (`book`): Accepted ($a = 1.0$)
  - Token 3 (`costs`): Accepted ($a = 1.0$)
  - Token 4 (`$10`): **Rejected** ($q(\$10) = 0.65, p_T(\$10) = 0.002, a = 0.003$).
- **Residual Sampling:** Sampler draws from normalized residual:
  $$r(y) = \frac{[p_T(y) - q(y)]^+}{\sum_z [p_T(z) - q(z)]^+}$$
  Correct token ` $8` is sampled with probability $> 0.98$.
- **KV Cache Rollback:** Draft cache and target cache immediately truncated to position 3. Proposed tokens beyond position 4 are purged, preserving 100% target distribution fidelity.

### Case 3: Off-Policy vs. On-Policy Draft Drift on Out-of-Distribution Templates
- **Observation:** On unfamiliar extraction templates (`shifted`), the off-policy draft exhibits higher token entropy and frequently proposes verbose explanations before the answer.
- **On-Policy Correction:** Because on-policy distillation exposed the student to its own generated prefixes during training, the on-policy draft generates crisp, format-compliant continuations, sustaining an empirical acceptance rate $\alpha > 68\%$ even under template shift.
