# Task 3: Qualitative Analysis of Speculative Sampling & Policy Distillation

Every example below comes from the logged traces in `runs/task3_results/case_study_traces.json`.

**How the traces were produced.**
- **Code and command:** `task3/case_studies.py`, run with `modal run --detach modal_task3.py --action case-studies --spawn` on an A10G (app `ap-uEvynTGDE3H6WF5rZhyI26`).
- **Prompts and settings:** exact speculative sampling on all 120 held-out prompts at γ = 4, temperature 1, with a 64-token cap.
- **Drafts:** the original 0.5B draft, plus the off-policy and on-policy students for seed 6304. Their LoRA adapters are merged into a fresh backbone.
- **Seeds:** each prompt uses the same generator seed as the Step 6 benchmark (6304 + 7·index).
- **Reproduction check:** mean acceptance matches Step 6 at γ = 4 to four decimals: 0.8595, 0.8973 and 0.8796.
- **What each round logs:** the drafted tokens, p(x), q(x) and a = min(1, p/q) for every examined proposal. It also logs the residual or bonus token, and at a rejection the residual mass Σ[p − q]⁺ plus the top-3 tokens of p and q.

---

## 1. Acceptance by workload (traced runs, γ = 4, accepted / examined proposals)

| Draft | Math (n = 60) | Familiar extraction (n = 30) | Shifted extraction (n = 30) |
| :--- | :---: | :---: | :---: |
| Original 0.5B | 88.5% | 83.0% | 83.9% |
| Off-policy, seed 6304 | 88.8% | 93.0% | 88.4% |
| On-policy, seed 6304 | 86.8% | 91.4% | 86.9% |

Distillation's gain sits almost entirely in short-form extraction, and it is largest on familiar templates:
- **Familiar extraction:** +10.0 points off-policy, +8.5 on-policy.
- **Shifted extraction:** +4.4 and +3.0 points.
- **Math:** off-policy is flat (+0.3). On-policy is slightly below the original draft (−1.7).

The cases below show the token-level mechanisms behind these numbers.

---

## 2. Case studies

### Case 1: Bonus tokens and a residual correction of a wrong quantity (GSM8K-0024, original draft)
**Prompt:** *"John makes himself a 6 egg omelet with 2 oz of cheese and an equal amount of ham. … How many calories is the omelet?"*

**Prefix so far:** "… 1. **Eggs**: John makes an omelet with"

| Round | Drafted (γ = 4) | Verification | Emitted |
| :---: | :--- | :--- | :--- |
| 13 | ` o` `me` `let` ` with` | All 4 accepted (a = 1 each; p ≥ 0.97, q ≥ 0.82). | 4 tokens plus bonus ` ` (p = 0.994). That is 5 tokens from one target pass. |
| 14 | `2` ` oz` ` of` ` eggs` | `2` rejected: q = 0.856, p = 0.0005, a = 0.0006. The target puts p = 0.999 on `6`. The draft's top 3 are `2` 0.856, `6` 0.137, `4` 0.002. Residual mass is 0.862. | Residual sample `6`. The unexamined ` oz of eggs` is discarded and the caches are rolled back. |
| 15 | ` eggs` `,` ` and` ` each` | All 4 accepted. `,` is accepted *stochastically*: p = 0.292 < q = 0.454, so a = 0.64. | 4 tokens plus bonus ` egg`. |

**Reading.** The draft attached the wrong number from the prompt, the "2 oz" of cheese, to the eggs. It did so with high confidence, so the acceptance test rejected it almost surely. The residual [p − q]⁺ is concentrated on `6`, the token the draft under-weighted. Sampling from it repairs the sequence without changing the output distribution. Round 15 shows the other half of the rule: a token the target likes *less* than the draft can still be accepted, with probability p/q.

### Case 2: Copying a salient number from the prompt (GSM8K-0030, off-policy draft, seed 6304)
**Prompt:** *"… The book weighs 4 pounds, cost $32, … the shipping company charges $0.35 per pound plus $0.08 per mile …"*

**Prefix so far:** "… - Weight of the book: 4 pounds\n - Cost per pound: $"

- **Round 10:** ` Cost` ` per` ` pound` `:` are all accepted. The last one is accepted with a = 0.90, since p = 0.873 < q = 0.967. The bonus token is ` $`.
- **Round 11:**
  - **Proposal:** the draft proposes `3` `2` `\n` `  `, which copies the book price "$32".
  - **Rejection:** `3` has q = 0.977 but p = 0.0009, so a = 0.0009.
  - **Target's choice:** the target puts p = 0.999 on `0` (residual mass 0.979), and the residual sample is `0`.
- **Round 12:** the draft proposes `.` `3` `5` `\n`. All are accepted (a ≥ 0.98), plus bonus `  `. The output reads "Cost per pound: $0.35".

**Reading.** Distillation did not remove a basic failure mode of the 0.5B draft: picking the most salient nearby number. These confident errors cost a whole round each, because every later proposal in that round is discarded. They are one reason math acceptance barely moves with distillation (Section 1).

### Case 3: Format compliance gained by distillation (SHORT-familiar-0008)
**Prompt:** *"Shipping label: destination code GB, serial 273. Output the destination code."* (gold: `GB`)

| Draft | Acceptance | Rounds (drafted → emitted) | Output |
| :--- | :---: | :--- | :--- |
| Original | 72.4% (31 tokens) | Round 1 drafts `The destination code GB`. ` GB` is rejected (q = 0.390, p ≈ 0), and the target samples ` provided`. Round 3 drafts ` which stands`. ` which` is rejected (q = 0.868, p = 0.369), and the residual gives ` and`. | "The destination code provided is GB, and the serial number is 273. …" |
| Off-policy | 100% (2 tokens) | Round 1 drafts `GB` `<\|im_end\|>`, and both are accepted. | "GB" |
| On-policy | 100% (2 tokens) | Same as off-policy. | "GB" |

The original draft wants to explain itself. The distilled drafts propose the bare answer followed immediately by end-of-turn. The target also places mass on that, so each request ends after one round.

A smaller version of the same effect appears on SHORT-shifted-0009 ("Which month is encoded in … 2021-06-22?"). The original draft proposes `June` `.`, and the `.` is rejected (q = 0.242, p = 0.028). Both distilled drafts propose `June` `<|im_end|>` and have both accepted.

**Greedy caveat.** In the standalone greedy evaluation (Step 7), the distilled drafts still answer this prompt verbosely: "The destination code provided is GB." The terse answer is a high-probability mode they have learned, not their argmax. This is consistent with the 33% familiar exact-match score.

### Case 4: Distilled drafts overshoot toward terseness on a shifted template (SHORT-shifted-0017)
**Prompt:** *"Entry country_code=CA; timestamp=2020. Extract the two-letter code only."* (gold: `CA`)

Here the **teacher itself** prefers to explain. Its first-token distribution is `The` 0.548, `To` 0.360, `CA` 0.029. Every draft's first proposal is the bare `CA`, and it is rejected in all three runs:

| Draft | q(`CA`) at round 1 | a | Acceptance on this prompt |
| :--- | :---: | :---: | :---: |
| Original | 0.799 | 0.036 | 75.0% |
| Off-policy | 0.973 | 0.029 | 57.1% |
| On-policy | 0.925 | 0.031 | 73.3% |

Later rounds repeat the pattern:
- **Round 2:** ` is` is proposed where the target wants ` for` (p = 0.922).
- **Round 4:** the off-policy draft proposes ` being` (q = 0.007, p ≈ 0), and the target supplies ` Canada`.

**Reading.** Distillation moved the drafts toward the teacher's *typical* short-form behaviour: the bare answer that wins on most familiar prompts (Case 3). On a shifted template where the teacher's own distribution is verbose, that learned prior points the wrong way. The off-policy draft is the most confident, and it loses the most acceptance here. Distillation does not help uniformly. Off-policy acceptance fell below the original draft's on 33 of the 120 prompts (8 of the 60 short-form ones), and Section 1 averages over them.

---

## 3. What the cases explain

- **Where the gains come from.** The acceptance gains come mostly from end-of-answer and format tokens on extraction prompts (Case 3), not from better arithmetic. On math, the draft's characteristic error is confidently copying a salient wrong number. Distillation leaves it in place (Cases 1–2), so math acceptance is essentially unchanged.
- **Exactness in practice.** Every correction above came from the residual [p − q]⁺. On the confident numeric errors (Cases 1–2), the residual mass was 0.86–0.98 and sat almost entirely on the target's token. On the format rejections (Cases 3–4), the two distributions overlap more, and the residual mass ranged from 0.12 to 0.96. Proposals the target liked less than the draft were still accepted with probability p/q (Case 1, round 15; Case 2, round 10), as the exact sampler requires.
- **Why speed does not follow.** Even 100%-acceptance rounds (Case 3) deliver at most γ + 1 = 5 tokens per target pass. With the draft costing c = 0.876 of a target step on A10G, that is not enough to beat target-only decoding (Section 4).

---

## 4. Measured Results and Caveats (from `runs/task3_results/all_results.json`)

### Reading the distillation training curves (`figures/task3_distillation_curves.png`)
The curves plot forward KL $D_{\mathrm{KL}}(p_T \,\|\, q_\phi)$ per update against teacher-scored tokens. Each method
is scored on **its own training prefixes**:
- **Off-policy** uses fixed teacher rollouts.
- **On-policy** uses rollouts sampled from the current student, which shift as it trains.

The two curves therefore measure KL under different, moving prefix distributions. On-policy's higher curve
does **not** mean it fits the teacher worse. The curves show each run's training dynamics and stability: one
transient spike near 12k tokens for on-policy seed 6304, then recovery, and no degeneration. To compare the
methods, use the Step 5 common prefix banks, where every draft is scored on identical prefixes.

### Measured speculative acceptance (120 held-out prompts, merged adapters)
| Draft | α at γ=2 | α at γ=4 | Speedup at γ=2 | Speedup at γ=4 |
| :--- | :---: | :---: | :---: | :---: |
| Original 0.5B | 86.2% | 86.0% | 0.67× | 0.62× |
| Off-policy (seeds 6304 / 6305) | 90.0 / 89.8% | 89.7 / 89.2% | 0.66 / 0.67× | 0.63 / 0.63× |
| On-policy (seeds 6304 / 6305) | 87.2 / 86.5% | 88.0 / 87.7% | 0.65 / 0.65× | 0.62 / 0.63× |

Off-policy distillation raises acceptance more than on-policy does. Every configuration is slower than the
target alone (51.1 tok/s) because the draft costs c = 0.876 of a target step on A10G. Break-even α is
unattainable at γ=2 and 0.968 at γ=4.
