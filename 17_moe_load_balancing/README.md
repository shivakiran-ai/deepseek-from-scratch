<div align="center">

<img width="100%" src="https://capsule-render.vercel.app/api?type=rect&color=0:0D3B6E,100:1A56A0&height=130&text=Topic%2017%20%E2%80%94%20MoE%20Load-Balancing%20Techniques&fontSize=25&fontColor=ffffff&fontAlignY=52&desc=Technical%20Report%20%7C%20Stage%204%3A%20Mixture%20of%20Experts%20%7C%20DeepSeek%20from%20Scratch&descSize=12&descAlignY=78"/>

<br/>

[![Topic](https://img.shields.io/badge/Topic-17%20of%2026-0D3B6E?style=for-the-badge)](.)
[![Stage](https://img.shields.io/badge/Stage%204-Mixture%20of%20Experts-1A56A0?style=for-the-badge)](.)
[![Document](https://img.shields.io/badge/Document-Concept%20%26%20Worked%20Example-2E75B6?style=for-the-badge)](.)
[![Leads To](https://img.shields.io/badge/Leads%20To-DeepSeekMoE-22C55E?style=for-the-badge)](.)
[![References](https://img.shields.io/badge/References-5%20%7C%20IEEE-F59E0B?style=for-the-badge)](.)

**[← Back to the DeepSeek from Scratch series](../README.md)**

</div>

---

## Abstract

Topic 16 built a mixture-of-experts layer and ended with two open problems. The router decides which experts each token uses, and nothing stops it from favouring a few of them. Favoured experts are trained more, become better, and attract even more tokens, while the rest sit idle — wasting parameters and creating compute bottlenecks. This report covers the three classic techniques used to keep the experts balanced, continuing the worked example of Topic 16: four tokens, three experts and the same expert selector weight matrix. The **auxiliary (importance) loss** sums each expert's routing weights into an **expert importance** score and penalises their spread, measured by the **coefficient of variation**. Because equal importance does not guarantee equal workload, the **load-balancing loss** combines two quantities per expert — the **router probability** $`p_i`$ and the **fraction of tokens dispatched** $`f_i`$ — into $`\alpha N \sum_i f_i p_i`$. Finally, **expert capacity** puts a hard limit on how many tokens one expert may process in a batch, with a **capacity factor** for slack. Every number in the example is verified in NumPy. These techniques are what made large sparse models such as the Switch Transformer train up to 7× faster than dense models; the auxiliary losses they rely on are also what DeepSeek later replaced with auxiliary-loss-free balancing (Topic 18).

---

## At a Glance

| | |
|---|---|
| **Topic** | 17 of 26 — Stage 4 (second topic) |
| **Document type** | Concept & worked example |
| **Core question** | How do we stop the router from sending most tokens to a few experts? |
| **Builds on** | Topic 16 — Mixture of Experts: Introduction |
| **Running example** | `"The next day is"` · 4 tokens · 3 experts · the expert selector weight matrix of Topic 16 |
| **Key results** | Importance loss $`= \lambda \cdot CV^2`$ · load-balancing loss $`= \alpha N \sum_i f_i p_i`$ · capacity $`= \tfrac{\text{tokens} \times k}{N} \times \text{capacity factor}`$ |
| **Key insight** | Balancing *importance* is not enough; the router must also balance the number of *tokens* each expert receives |
| **Leads to** | Topic 18 — DeepSeek's MoE: fine-grained and shared experts, auxiliary-loss-free balancing |
| **Main artifact** | `Topic17_MoELoadBalancing.docx` — technical report with 9 figures |
| **Version** | 1.0 · December 2026 |

---

## 1. The Problem: Unbalanced Experts

In MoE models, the routing mechanism selects a subset of experts for each input. If some experts get chosen too often while others are under-utilised, it leads to:

- **Inefficient learning.** Popular experts receive most of the gradient updates and keep improving; idle experts barely train, so their parameters are wasted.
- **Self-reinforcement.** A better-trained expert gets higher router scores, so it is chosen even more — the imbalance grows on its own.
- **Compute bottlenecks.** In practice experts are spread across devices. An overloaded expert makes every other device wait for it.

Three techniques address this, and the report follows them in order:

| Step | Technique | What it balances | How |
|---|---|---|---|
| 8 | Auxiliary (importance) loss | total routing weight per expert | extra loss term $`\lambda \cdot CV^2`$ |
| 9 | Load-balancing loss | routing weight **and** token count per expert | extra loss term $`\alpha N \sum_i f_i p_i`$ |
| 10 | Expert capacity | tokens per expert per batch | hard limit; overflow tokens are rerouted or dropped |

Throughout, we use the expert selector weight matrix from the worked example of Topic 16, with rounded values: four tokens, three experts, two experts per token.

| | E1 | E2 | E3 |
|---|---|---|---|
| T1 · The | 0 | 0.6 | 0.4 |
| T2 · next | 0.9 | 0 | 0.1 |
| T3 · day | 0 | 0.4 | 0.6 |
| T4 · is | 0.5 | 0 | 0.5 |

---

## 2. Step 8 — The Auxiliary (Importance) Loss

An **auxiliary loss** term is added to the main training loss to penalise imbalanced expert selection, pushing the router towards a more uniform distribution [1].

### 2.1 Expert importance

Each column of the expert selector weight matrix gives the weights assigned to one expert, across all tokens. Summing a column gives that expert's **expert importance**:

```math
\mathrm{Importance}_i = \sum_{t=1}^{T} g_{t,i}
```

<p align="center"><img src="./images/fig1_expert_importance.png" width="100%"/></p>

<p align="center"><sub><b>Figure 1.</b> Expert importance is the sum of each column of the expert selector weight matrix: 1.4 for E1, 1.0 for E2 and 1.6 for E3.</sub></p>

- For E1: $`0 + 0.9 + 0 + 0.5 = 1.4`$ — the total weight E1 receives across all tokens.
- For E2: $`0.6 + 0 + 0.4 + 0 = 1.0`$, and for E3: $`0.4 + 0.1 + 0.6 + 0.5 = 1.6`$.
- Every row sums to 1, so the importances always sum to the number of tokens, here 4.

### 2.2 Measuring the spread: coefficient of variation

In a **balanced** MoE model, every expert has equal importance. We should therefore penalise the model when the importance scores vary a lot, since that means some experts are much more important than others. The quantity that measures this is the **coefficient of variation (CV)**:

```math
CV = \frac{\sigma}{\mu} = \frac{\text{standard deviation of the importances}}{\text{mean of the importances}}
```

<p align="center"><img src="./images/fig2_coefficient_of_variation.png" width="90%"/></p>

<p align="center"><sub><b>Figure 2.</b> The importances 1.4, 1.0 and 1.6 have mean 1.33 and standard deviation 0.249, so CV = 0.187.</sub></p>

```math
\mu = \frac{1.4 + 1.0 + 1.6}{3} = 1.333, \qquad \sigma = \sqrt{\frac{(0.067)^2 + (0.333)^2 + (0.267)^2}{3}} = 0.249, \qquad CV = \frac{0.249}{1.333} = 0.187
```

- CV is **0** when all experts have exactly the same importance, and grows as they spread apart.
- Dividing by the mean makes CV independent of scale: it measures *relative* imbalance.

### 2.3 The importance loss

The auxiliary loss is the squared CV, times a scaling factor $`\lambda`$, added to the LLM loss:

```math
\mathcal{L}_{\mathrm{importance}} = \lambda \cdot CV^2 = \lambda \cdot 0.187^2 = \lambda \cdot 0.035, \qquad \mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{LLM}} + \mathcal{L}_{\mathrm{importance}}
```

Adding this term ensures that the expert importance is distributed uniformly among the experts: the gradient of $`CV^2`$ lowers the router scores of experts with high importance and raises those with low importance.

---

## 3. Why Equal Importance Is Not Enough

The importance loss is useful, but assigning equal importance to experts does **not** necessarily lead to uniform token routing.

<p align="center"><img src="./images/fig3_importance_vs_load.png" width="90%"/></p>

<p align="center"><sub><b>Figure 3.</b> Both experts have importance 2.0, so CV = 0 and the importance loss is zero. Yet E1 is the top choice of one token and E2 of three.</sub></p>

- If you add up the weights in each column, both experts sum to 2.0: they have **equal importance**.
- However, E1 is the top choice of only **one** token, with high confidence, while E2 is the top choice of **three** tokens, with lower confidence per token.
- If the number of tokens sent to each expert is non-uniform, it can lead to **high memory use** and reduced MoE performance on the busiest expert.

As a result, we want to make sure that the **load** of every expert — the number of tokens it receives — is balanced too. To do this we use a **load-balancing loss**.

---

## 4. Step 9 — The Load-Balancing Loss

The load-balancing loss of the Switch Transformer [2] uses two quantities per expert.

### 4.1 Router probability $`p_i`$

The first step is to calculate the probability that the router chooses a given expert, $`p_i`$. We take the expert importance values and divide each by the number of tokens, so the $`p_i`$ sum to 1:

```math
p_i = \frac{1}{T} \sum_{t=1}^{T} g_{t,i} = \frac{\mathrm{Importance}_i}{T}
```

<p align="center"><img src="./images/fig4_router_probability.png" width="100%"/></p>

<p align="center"><sub><b>Figure 4.</b> Dividing the expert importances by the 4 tokens gives the router probabilities 0.35, 0.25 and 0.40.</sub></p>

- $`p_1 = 1.4 / 4 = 0.35`$, $`p_2 = 1.0 / 4 = 0.25`$, $`p_3 = 1.6 / 4 = 0.40`$.
- $`p_i`$ is the average weight the router gives expert $`i`$: the fraction of router probability allocated to it.

### 4.2 Fraction of tokens dispatched $`f_i`$

The next step is to calculate the **fraction of tokens dispatched** to each expert, again from the expert selector weight matrix. Following the Switch Transformer, each token counts towards its **highest-weight** expert:

```math
f_i = \frac{1}{T} \sum_{t=1}^{T} \mathbb{1}\bigl[\, i = \arg\max_j g_{t,j} \,\bigr]
```

<p align="center"><img src="./images/fig5_fraction_dispatched.png" width="100%"/></p>

<p align="center"><sub><b>Figure 5.</b> The highest-weight expert of each token, boxed. E1 receives 2 of the 4 tokens, E2 and E3 one each.</sub></p>

- $`f_1 = 2/4 = 0.50`$, $`f_2 = 1/4 = 0.25`$, $`f_3 = 1/4 = 0.25`$.
- *"is"* has a tie (0.5 and 0.5); it is counted for the lower-index expert, E1.
- Counting **every** expert with a non-zero weight instead gives $`2/4, 2/4, 4/4`$, which sums to $`k = 2`$ rather than 1. Both versions appear in practice; the calculation below uses the top-choice count, so that $`f_i`$ and $`p_i`$ are both fractions that sum to 1.

### 4.3 Why the product $`f_i \, p_i`$?

Consider 4 tokens and 2 experts, and two different routers.

<p align="center"><img src="./images/fig6_two_cases.png" width="100%"/></p>

<p align="center"><sub><b>Figure 6.</b> Case 1 sends every token to E1, giving the sum of f·p = 1. Case 2 splits the work evenly and gives ½. The balanced router has the smaller value.</sub></p>

- **Case 1.** E1 hogs all the limelight and E2 receives no token at all: $`\sum_i f_i p_i = 1 \cdot 1 + 0 \cdot 0 = 1`$.
- **Case 2.** Much more balanced: the expert importance is the same across experts, and the fraction of tokens routed to each is also the same: $`\sum_i f_i p_i = \tfrac12 \cdot \tfrac12 + \tfrac12 \cdot \tfrac12 = \tfrac12`$.

Minimising $`\sum_i f_i p_i`$ therefore favours routers where **both** $`p_i`$ and $`f_i`$ are uniform: $`p_i`$ uniform means equal importance, and $`f_i`$ uniform means uniform token routing.

### 4.4 The loss

```math
\mathcal{L}_{\mathrm{balance}} = \alpha \cdot N \cdot \sum_{i=1}^{N} f_i \, p_i
```

where $`f_i`$ is the fraction of tokens sent to expert $`i`$, $`p_i`$ the fraction of router probability allocated to expert $`i`$, $`N`$ the number of experts and $`\alpha`$ a scaling factor.

<p align="center"><img src="./images/fig7_load_balancing_loss.png" width="100%"/></p>

<p align="center"><sub><b>Figure 7.</b> The router probabilities and dispatch fractions of the worked example combined into the load-balancing loss.</sub></p>

With $`\alpha = 0.01`$ and our three experts:

```math
\mathcal{L}_{\mathrm{balance}} = 0.01 \times 3 \times (0.50 \cdot 0.35 + 0.25 \cdot 0.25 + 0.25 \cdot 0.40) = 0.01 \times 3 \times 0.3375 \approx 0.0101
```

- **The factor $`N`$** makes the loss independent of the number of experts: a perfectly balanced router has $`f_i = p_i = 1/N`$, so $`N \sum_i f_i p_i = N \cdot N \cdot \tfrac{1}{N^2} = 1`$ and the loss equals $`\alpha`$, whatever $`N`$ is. Our router gives 0.0101, just above 0.01, so it is nearly balanced.
- **How the gradient works.** $`f_i`$ is a count and has no gradient; $`p_i`$ is an average of softmax outputs and does. The gradient of $`f_i p_i`$ with respect to $`p_i`$ is $`f_i`$, so the experts that receive **more tokens** have their router probabilities pushed down the hardest.

In other words, minimising this loss encourages:

1. Experts with **high importance** $`p_i`$ to handle proportionally more tokens, increasing $`f_i`$ to match;
2. Experts with **low importance** to handle proportionally fewer tokens, decreasing the mismatch.

This alignment reduces the overall imbalance between assigned importance (probability) and actual routing (dispatch). By minimising the load-balancing loss, the model is mathematically pushed to distribute tokens in proportion to how much each expert is trusted, resulting in a more efficient and balanced use of the MoE architecture.

---

## 5. Step 10 — Expert Capacity

There is one more issue an MoE model faces: **expert overload**, where some experts receive a disproportionately high number of tokens while others receive none. The two losses discourage this during training, but they cannot prevent it in a single batch. Ideally we want all our experts to contribute. To guarantee a limit, we introduce **expert capacity**: the maximum number of tokens a single expert can process in a given batch.

```math
\text{expert capacity} = \frac{\text{tokens per batch}}{\text{number of experts}} \times \text{capacity factor}, \qquad \text{tokens per batch} = \text{batch size} \times \text{sequence length} \times k
```

- $`k`$ is the number of experts chosen for each token (top-$`k`$).
- The **capacity factor** is a scaling factor, typically greater than 1, that allows some flexibility.
- **Capacity factor = 1:** each expert gets exactly an even split of the tokens.
- **Capacity factor > 1:** each expert can handle more than its fair share, absorbing some imbalance. Values around 1.0 – 2.0 are common [2].
- **Capacity factor < 1:** some tokens may be dropped even when routing is balanced.
- When expert capacity is exceeded, the excess tokens are either **dropped** — they skip the MoE layer and pass through on the residual connection — or **handled by another expert**, depending on the implementation.

<p align="center"><img src="./images/fig8_expert_capacity.png" width="100%"/></p>

<p align="center"><sub><b>Figure 8.</b> Without capacity, all four tokens go to E1. With an expert capacity of 2, E1 accepts “The” and “next”, and the overflow tokens “day” and “is” are handled by E2 and E3.</sub></p>

For our example — one sequence of 4 tokens, top-1 routing, 3 experts and a capacity factor of 1.5:

```math
\text{expert capacity} = \frac{1 \times 4 \times 1}{3} \times 1.5 = 2
```

- Without a capacity limit, a skewed router could send all four tokens to E1.
- With capacity 2, E1 accepts the first two tokens; the rest go elsewhere, and every expert contributes.

---

## 6. Why It Pays Off

Steps 1 – 10 across Topics 16 and 17 show the entire workflow of how a mixture-of-experts model is applied in practice. Unlike dense models, where all parameters are used for every input, an MoE layer activates only a subset of experts per token (for example 1 or 2). This reduces the number of **active parameters** per forward pass, leading to:

1. **Lower FLOPs** (floating-point operations) per training step and per generated token;
2. **More total parameters for the same cost**, allowing larger models without a proportional increase in compute.

Load balancing is what makes these savings real: without it, a few experts do all the work and the others are dead weight.

<p align="center"><img src="./images/fig9_training_speedup.png" width="85%"/></p>

<p align="center"><sub><b>Figure 9.</b> Schematic: an MoE model reaches the dense model's final quality in a fraction of the training time. Fedus et al. [2] measured up to a 7× pre-training speed-up over T5-Base with 32, 64 and 128 experts.</sub></p>

---

## 7. Verifying the Numbers in NumPy

The check below recomputes every number of the worked example: the expert importances, the CV, the router probabilities, the dispatch fractions and the load-balancing loss.

```python
import numpy as np

# expert-selector weight matrix: 4 tokens, 3 experts, top-2 routing
G = np.array([[0.0, 0.6, 0.4],
              [0.9, 0.0, 0.1],
              [0.0, 0.4, 0.6],
              [0.5, 0.0, 0.5]])
T, N = G.shape
alpha = 0.01                                     # scaling factor

# 1. importance loss: coefficient of variation of expert importance
importance = G.sum(axis=0)                       # column sums
cv = importance.std() / importance.mean()        # population std
print("importance:", importance, " CV =", round(cv, 3), " CV^2 =", round(cv**2, 4))

# 2. load-balancing loss: f_i (fraction dispatched) and p_i (router probability)
p = importance / T                               # mean weight per expert
top1 = G.argmax(axis=1)                          # each token's highest-weight expert
f = np.bincount(top1, minlength=N) / T
loss = alpha * N * np.sum(f * p)
print("p =", p, " f =", f, " loss =", round(loss, 4))

# 3. the same loss for a perfectly balanced router is alpha
print("balanced:", round(alpha * N * np.sum(np.full(N, 1/N) ** 2), 4))
```

```
importance: [1.4 1.  1.6]  CV = 0.187  CV^2 = 0.035
p = [0.35 0.25 0.4 ]  f = [0.5  0.25 0.25]  loss = 0.0101
balanced: 0.01
```

- Every value matches the worked example.
- The balanced case gives exactly $`\alpha = 0.01`$, the minimum the factor $`N`$ is designed to produce.

---

## 8. Limits and What Comes Next

These three techniques made large sparse models trainable, but each has a cost:

- **Auxiliary losses compete with the main objective.** If $`\alpha`$ or $`\lambda`$ is too large, the router is pushed to balance at the expense of choosing the best experts, hurting model quality; too small, and the imbalance returns.
- **Dropped tokens lose information.** Tokens beyond capacity skip the expert computation altogether.
- **Capacity costs memory.** A larger capacity factor reserves buffer space that often goes unused.

DeepSeek addresses the first problem directly. DeepSeek-V3 [4] introduces **auxiliary-loss-free load balancing**: instead of an extra loss term, a per-expert bias is added to the routing scores and adjusted after each step — lowered for overloaded experts, raised for underloaded ones — so the router stays balanced without distorting the training objective. Together with fine-grained and shared experts [5], this is the subject of Topic 18.

---

## Key Technical Observations

1. **Unbalanced routing is self-reinforcing**: favoured experts train more, score higher and attract more tokens.
2. **Expert importance** is the column sum of the expert selector weight matrix; the importances sum to the number of tokens.
3. **The coefficient of variation** $`\sigma / \mu`$ measures relative imbalance and is 0 when every expert is equally important.
4. **The importance loss** $`\lambda \cdot CV^2`$ balances routing weight, but not token counts.
5. **Equal importance does not imply equal load**: an expert can receive many tokens with low weight each.
6. **The load-balancing loss** $`\alpha N \sum_i f_i p_i`$ combines router probability and fraction dispatched, and equals $`\alpha`$ for a perfectly balanced router.
7. **Only $`p_i`$ carries a gradient**, and it is weighted by $`f_i`$: the busiest experts are pushed down the hardest.
8. **Expert capacity** caps tokens per expert per batch; the capacity factor sets the slack, and overflow tokens are rerouted or dropped.
9. **Balanced routing is what turns sparsity into real savings** — up to 7× faster pre-training in the Switch Transformer.
10. **Auxiliary losses trade quality for balance**, which DeepSeek removes with auxiliary-loss-free balancing (Topic 18).

---

## References

References are listed in IEEE numeric format.

| # | Authors | Title | Venue | Year |
|---|---|---|---|---|
| 1 | N. Shazeer, A. Mirhoseini, K. Maziarz, A. Davis, Q. Le, G. Hinton, J. Dean | Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer | *ICLR* | 2017 |
| 2 | W. Fedus, B. Zoph, N. Shazeer | Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity | *JMLR* | 2022 |
| 3 | D. Lepikhin et al. | GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding | *ICLR* | 2021 |
| 4 | DeepSeek-AI | DeepSeek-V3 Technical Report | *arXiv:2412.19437* | 2024 |
| 5 | D. Dai et al. | DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models | *ACL* | 2024 |

---

## Files in This Directory

| File | Description |
|------|-------------|
| `README.md` | This document — conceptual summary and reader entry point |
| `Topic17_MoELoadBalancing.docx` | Primary artifact (v1.0) — technical report: title page, abstract, contents, 8 sections, 9 embedded figures, IEEE references |
| `Topic17_MoELoadBalancing.pdf` | PDF version of the report |
| `images/` | The 9 figures used in this README and the report |

---

## Navigation

**Previous:** &nbsp; [Topic 16 — Mixture of Experts: Introduction](../16_moe_intro/README.md) &nbsp;·&nbsp; *Experts, routers and sparsity*

**Next:** &nbsp; [Topic 18 — DeepSeek's Mixture of Experts](../18_deepseek_moe/README.md) &nbsp;·&nbsp; *Fine-grained, shared experts and auxiliary-loss-free balancing*

---

<div align="center">

**DeepSeek from Scratch**  
A technical report series rebuilding the key ideas behind DeepSeek-V2 / V3 from first principles.

**Shiva Kiran Dadishetty** &nbsp;·&nbsp; Independent Research &nbsp;·&nbsp; Texas, USA  
[github.com/shivakiran-ai/deepseek-from-scratch](https://github.com/shivakiran-ai/deepseek-from-scratch)

*Document version 1.0 &nbsp;·&nbsp; Last updated December 2026*

<img width="100%" src="https://capsule-render.vercel.app/api?type=waving&color=0:1A56A0,100:0D3B6E&height=80&section=footer"/>

</div>
