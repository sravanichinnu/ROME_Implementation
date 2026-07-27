# Locating and Editing a Factual Association in GPT-2 (ROME, simplified reimplementation)

A from-scratch, simplified reimplementation of the core method from ["Locating and Editing Factual Associations in GPT"](https://arxiv.org/abs/2202.05262) (Meng, Bau, Andonian, Belinkov, 2022) — known as ROME. This project asks two questions about GPT-2-small: **where** does it store a specific fact, and **can that fact be surgically edited** by directly modifying one weight matrix, with no retraining?

Built on GPT-2-small (124M parameters, `gpt2` via HuggingFace `transformers`), running entirely on free-tier Colab.

## Motivation

This reimplementation was built as a hands-on entry point into mechanistic interpretability and model editing, two active areas of LLM research. It's also a direct nod to work coming out of Northeastern's Khoury College — David Bau, a co-author of the original ROME paper, leads an interpretability lab there.

## Method

The project follows the paper's two-stage approach:

**1. Causal tracing** — locating where a fact is stored. Given the prompt "The Eiffel Tower is located in the city of," GPT-2 correctly predicts "Paris" (6.38% probability — GPT-2-small's predictions are generally not highly peaked, even for facts it gets right). To find *where* this knowledge lives, I:
   - **Corrupted** the subject tokens ("Eiffel Tower") by adding Gaussian noise directly to their embeddings, which collapses the correct answer's probability (down to ~0.1% when averaged over 10 noise draws).
   - **Restored** one layer's hidden state at a time, at the last subject token position, from a clean run into the corrupted run, using PyTorch forward hooks — and measured how much of the original probability came back.
   - Swept this restoration across all 12 transformer layers.

**2. Rank-one weight editing** — using the located layer to perform a targeted edit. Using Layer 3 (the layer with the strongest, if modest, recovery signal), I:
   - Captured **k\*** — the vector representing "Eiffel Tower" as input to that layer's MLP down-projection.
   - Optimized **v\*** — a target output vector, via 20 steps of gradient descent, chosen so that outputting it in place of the MLP's normal output shifts the model's prediction toward a new target word ("Rome").
   - Applied a closed-form **rank-one update** to the down-projection weight matrix, solving exactly for the new fact at that one key, while leaving the rest of the matrix untouched.

## Results

| Test | Metric | Result |
|---|---|---|
| Clean baseline | P("Paris") | 6.38% |
| Corrupted (avg. of 10 noise draws) | P("Paris") | 0.099% |
| Causal tracing (best layer) | Layer 3, avg. recovery | 0.24% (weak, no single dominant layer found) |
| **Post-edit, exact trained prompt** | P("Paris") → P("Rome") | 0.0002% → **99.39%** |
| **Generalization** (paraphrase, unseen during editing) | P("Paris") → P("Rome") | 0.015% → **3.65%** |
| **Specificity** (unrelated fact: Statue of Liberty → New York) | Original model → Edited model | 2.13% → 1.01% |

The edit itself is dramatic and precise on the exact prompt it was fit to, and the fact that it also shifts (albeit less strongly) on a differently-worded paraphrase suggests the edit changed something about how the model represents the fact, not just a memorized string. The modest drop in the unrelated "Statue of Liberty" fact is expected collateral drift, not a red flag — explained below.

## Honest limitations vs. the original paper

This is a **simplified** reimplementation, and the gaps are deliberate, understood trade-offs rather than oversights:

- **No covariance-based regularization.** The original method computes a covariance matrix (C) of typical layer inputs across a large text corpus (Wikipedia), and uses it to find the *least disruptive* direction for the edit — one that minimally affects nearby, unrelated facts sharing similar input directions. Gathering that corpus statistic is expensive and wasn't practical on this timeline, so this version uses a plain (identity-covariance) rank-one update instead. This directly explains the modest specificity drift observed above — the real method's C⁻¹ term exists precisely to prevent this kind of collateral effect, and skipping it should be expected to cost some specificity.
- **Single-prompt key vector**, rather than averaging k\* across multiple phrasings of the subject (as the paper does for robustness).
- **Weaker, more diffuse causal tracing signal** than the original paper reports. On GPT-2-XL (1.5B parameters), the paper finds a sharp, dominant peak layer. On GPT-2-small (124M parameters), the recovery effect across layers was much flatter, with only a mild lean toward layers 3 and 6. This is plausibly because a much smaller model distributes factual knowledge less cleanly across distinct layers — an interesting difference worth further exploration, not a bug in the implementation (verified via a fair, equally-averaged corrupted-only baseline for comparison).

## What I'd try next

- Recalibrate the corruption noise scale against the true empirical standard deviation of GPT-2's embeddings (the paper uses 3× this value; this version used a fixed constant).
- Average k\* over several different phrasings of the same fact, per the original method.
- Test whether a real covariance-based update meaningfully reduces the specificity drift observed here.
- Repeat the causal tracing sweep on a larger GPT-2 variant to see if the layer-localization signal sharpens with model size.

## Stack

Python, PyTorch, HuggingFace `transformers`, Google Colab (free-tier GPU).
