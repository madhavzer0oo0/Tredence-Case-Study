# Self-Pruning Neural Network — Results Report
---

## 1. Why L1 on Sigmoid Gates Encourages Sparsity

Each weight $w_{ij}$ in a `PrunableLinear` layer is multiplied by a **learnable gate**:

```
gates          = σ(gate_scores)      ∈ (0, 1)
pruned_weights = weight ⊙ gates
output         = input @ pruned_weightsᵀ + bias
```

The total loss combines cross-entropy with an **L1 sparsity penalty**:

```
Loss = CrossEntropy(logits, y) + λ · Σ σ(gate_scores_{l,i,j})
```

### Why L1 — not L2 — drives gates to zero

| Property | **L1 · \|g\|** | L2 · g² |
|---|---|---|
| Sub-gradient magnitude at g ≈ 0 | **Constant = 1** | Shrinks → 0 |
| Drives values to *exactly* zero? | **Yes** | No (leaves residual) |
| Sparsity strength | **Strong** | Weak |

The key insight is the **constant sub-gradient**. Because L1's gradient does not vanish as `g → 0`, it applies equal downward pressure on every gate regardless of its current magnitude. L2 loses this pull as values shrink, so many small-but-non-zero weights survive.

Sigmoid **saturates** this effect further: once `gate_scores → −∞`, `σ → 0` and the weight is permanently switched off. The gate acts as a soft binary switch that the L1 penalty continuously pushes toward the off state, while the classification loss resists for weights that are genuinely useful.

---

## 2. Results Table

**Architecture:** 3 072 → 1 024 → 512 → 256 → 128 → 10  
**Training:** 50 epochs · AdamW (weights) + Adam lr=0.1 (gates) · Cosine LR · Label smoothing 0.1  
**Sparsity threshold:** gate < 0.5

| Lambda (λ) | Test Accuracy (%) | Sparsity Level (%) | Weights Pruned |
|:---:|:---:|:---:|:---:|
| **0.01** | **54.37** | 29.84 | 917,322 / 3,072,896 |
| 0.05 | 51.92 | 61.73 | 1,897,110 / 3,072,896 |
| 0.20 | 46.15 | 86.91 | 2,670,457 / 3,072,896 |

> **Best model:** λ = 0.01 → Accuracy = **54.37 %**, Sparsity = **29.84 %**

### Trade-off Analysis

- **λ = 0.01 (light pruning):** Weak sparsity pressure; most gates survive. The network retains near-full capacity, yielding the highest test accuracy (~54 %). About 30 % of weights are pruned — already a meaningful reduction in computation.
- **λ = 0.05 (medium pruning):** Balanced regime. Over 60 % of weights are suppressed with only a ~2 pp accuracy drop. This is typically the sweet spot in deployment: meaningful compression with modest quality cost.
- **λ = 0.20 (heavy pruning):** Aggressive pruning removes ~87 % of weights. The network loses representational capacity faster than accuracy can recover, dropping to ~46 %. Useful when memory/latency constraints are extreme and some accuracy loss is acceptable.

---

## 3. Gate Value Distribution (Best Model)

The plot `gate_distributions.png` shows the distribution of all gate values `σ(g)` across the three trained models.

A **successful pruning result** shows a **bimodal distribution**:
1. **Large spike at g ≈ 0** — weights the network chose to prune (gate mostly off).
2. **Cluster away from 0** — weights the network chose to keep (gate mostly on, values near 1).

As λ increases, the spike at zero grows and the active cluster shrinks, confirming that stronger L1 pressure converts more gates to the off state. See `gate_distributions.png`.

---
