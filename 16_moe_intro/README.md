<div align="center">

<img width="100%" src="https://capsule-render.vercel.app/api?type=rect&color=0:0D3B6E,100:1A56A0&height=130&text=Topic%2016%20%E2%80%94%20Mixture%20of%20Experts%3A%20Introduction&fontSize=25&fontColor=ffffff&fontAlignY=52&desc=Technical%20Report%20%7C%20Stage%204%3A%20Mixture%20of%20Experts%20%7C%20DeepSeek%20from%20Scratch&descSize=12&descAlignY=78"/>

<br/>

[![Topic](https://img.shields.io/badge/Topic-16%20of%2026-0D3B6E?style=for-the-badge)](.)
[![Stage](https://img.shields.io/badge/Stage%204-Mixture%20of%20Experts-1A56A0?style=for-the-badge)](.)
[![Document](https://img.shields.io/badge/Document-Concept%20%26%20Worked%20Example-2E75B6?style=for-the-badge)](.)
[![Leads To](https://img.shields.io/badge/Leads%20To-Load%20Balancing-22C55E?style=for-the-badge)](.)
[![References](https://img.shields.io/badge/References-6%20%7C%20IEEE-F59E0B?style=for-the-badge)](.)

**[← Back to the DeepSeek from Scratch series](../README.md)**

</div>

---

## Abstract

Stage 3 made attention cheap at inference by shrinking the KV cache. Stage 4 turns to the other large block of every transformer layer: the **feed-forward network (FFN)**, which holds most of a model's parameters. In a standard transformer every token passes through the whole FFN, so every parameter is used for every token. A **mixture-of-experts (MoE)** layer replaces that single FFN with several smaller FFNs, the **experts**, and a small **router** that decides, for each token, which few experts to use. Only those experts run. This is **sparsity**: the model can hold many more parameters in total, while the computation per token depends only on the handful of experts that are active. This report builds the idea from the ground up. It counts the parameters in a dense FFN, introduces experts and sparse activation, and shows how routing differs from layer to layer and from token to token. It then works through a complete MoE layer by hand, for the four tokens *"The next day is"* with 3 experts and $`k = 2`$ experts per token: the routing matrix, top-$`k`$ selection, masking with $`-\infty`$, softmax, and the weighted sum of expert outputs. A short NumPy check confirms that running only the chosen experts gives exactly the same output as running all of them and masking. The two problems this design creates — uneven expert use and the need to balance it — are the subject of Topic 17.

---

## At a Glance

| | |
|---|---|
| **Topic** | 16 of 26 — Stage 4 (first topic) |
| **Document type** | Concept & worked example |
| **Core question** | How can a model have many more parameters without spending more computation on each token? |
| **Builds on** | Topic 03 — The transformer block and its feed-forward network |
| **Running example** | `"The next day is"` · input $`(4, 8)`$ · 3 experts · top-$`k = 2`$ |
| **Key result** | $`\mathbf{y} = \sum_{i \in \mathrm{TopK}} g_i(\mathbf{x}) \, E_i(\mathbf{x})`$ — each token is a weighted sum of its $`k`$ chosen experts |
| **Key insight** | Total parameters grow with the number of experts; computation per token grows only with $`k`$ |
| **Leads to** | Topic 17 — Load Balancing · Topic 18 — DeepSeekMoE |
| **Main artifact** | `Topic16_MixtureOfExperts.docx` — technical report with 11 figures |
| **Version** | 1.0 · December 2026 |

---

## 1. The Feed-Forward Network

Another innovation made by DeepSeek is a very creative use of a technique called **mixture of experts (MoE)**. To see what it changes, start with the block it replaces.

In a traditional transformer block, a standard **feed-forward neural network** sits after attention. It **expands** each token from the embedding dimension $`d`$ to $`4d`$, applies a non-linearity, and **contracts** it back to $`d`$:

```math
\mathrm{FFN}(\mathbf{x}) = \mathrm{GELU}(\mathbf{x} W_1) \, W_2, \qquad W_1 \in \mathbb{R}^{d \times 4d}, \quad W_2 \in \mathbb{R}^{4d \times d}
```

<p align="center"><img src="./images/fig1_dense_ffn.png" width="100%"/></p>

<p align="center"><sub><b>Figure 1.</b> The feed-forward network in a transformer block, with d = 768. The expansion to 4d lets the model explore a much richer space before contracting back.</sub></p>

- The feed-forward network is one of the key components of the language-model architecture: the expansion lets the model explore a much richer space.
- One thing to note is **how many parameters** it takes. With $`d = 768`$, as in GPT-2:

```math
\underbrace{768 \times 3072}_{\text{expansion}} + \underbrace{3072 \times 768}_{\text{contraction}} = 4{,}718{,}592 \approx 4.7\text{M per block}, \qquad 12 \times 4.7\text{M} \approx 57\text{M}
```

- The feed-forward network has a lot of parameters: about two thirds of each block's weights, since attention has $`4d^2 \approx 2.4`$M. This affects both the **training time** and the **inference time** of the language model as a whole, because every token passes through all of them.

---

## 2. Experts

In a mixture-of-experts model, we have multiple neural networks called **experts** in the transformer block, in place of the single FFN.

<p align="center"><img src="./images/fig2_moe_layer.png" width="100%"/></p>

<p align="center"><sub><b>Figure 2.</b> A mixture-of-experts layer with 4 experts. Each expert is a compression–expansion FFN like Figure 1; the router decides which experts each token uses.</sub></p>

- Each expert is a feed-forward network with the same input and output size $`d`$ as the original FFN.
- A small **router** looks at each token and decides which experts it should go to.
- The rest of the block — layer norms, attention, residual connections — is unchanged.

---

## 3. Why Add Multiple Experts? Sparsity

There are two main advantages:

1. Adding multiple experts allows models to be **pre-trained with far less compute** than a dense model (without experts) of the same size.
2. It allows **much faster inference** than a dense model of the same size.

Both come from one idea, the **idea of sparsity**:

- In a **dense model**, every input token passes through all the parameters (all layers and neurons).
- In contrast, a **mixture of experts** has multiple experts (think of them as sub-networks, or feed-forward layers), but only a **small subset** — for example 2 out of 64 — is activated for any given input.

<p align="center"><img src="./images/fig3_dense_vs_sparse.png" width="100%"/></p>

<p align="center"><sub><b>Figure 3.</b> A dense model sends every token through one large FFN. A sparse model sends each token only to the experts the router selects; here the token “1” activates Expert 4 only.</sub></p>

With 64 experts, each one can also be **smaller** than the original FFN. Suppose each expert has a hidden dimension of 128 and only 2 are activated per token:

| | Dense FFN | MoE, 64 experts, 2 active |
|---|---|---|
| Hidden neurons per token | $`3072`$ | $`2 \times 128 = 256`$ |
| Hidden neurons in total | $`3072`$ | $`64 \times 128 = 8192`$ |
| Parameters used per token | $`\approx 4.7`$M | $`2 \times 2 \times 768 \times 128 \approx 0.39`$M |
| Parameters stored | $`\approx 4.7`$M | $`64 \times 2 \times 768 \times 128 \approx 12.6`$M |

The MoE layer stores about $`2.7\times`$ more parameters, yet each token uses about $`12\times`$ fewer. In general, with $`N`$ experts of which $`k`$ are active:

```math
\text{parameters stored} \propto N, \qquad \text{computation per token} \propto k
```

This is why MoE models are described by two numbers: **total** parameters and **active** parameters. DeepSeek-V3, for example, has 671B parameters in total but activates only 37B for each token [3].

---

## 4. Routing Differs by Layer and by Token

Every transformer block has its **own** set of experts and its **own** router. If a token is routed to Expert 1 in transformer block 1, it is not necessary that it goes to Expert 1 in block 2: it can be routed to a different expert there.

<p align="center"><img src="./images/fig4_routing_across_layers.png" width="80%"/></p>

<p align="center"><sub><b>Figure 4.</b> The token “1” in “What is 1 + 1 ?” takes a different path through the experts of each decoder block. Expert 1 of block 1 and Expert 1 of block 12 are different networks.</sub></p>

The route also changes from one generated token to the next. Each new token is routed on its own:

<p align="center"><img src="./images/fig5_routing_per_pass.png" width="100%"/></p>

<p align="center"><sub><b>Figure 5.</b> Three generation passes. Each pass routes the newest token through its own path of experts in each block, producing “MoE”, then “is”, then “the”.</sub></p>

- Experts in different transformer blocks may become **specialised** on different kinds of input.
- The specialisation is **learned**, not assigned. Studies of trained MoE models find that experts tend to specialise in patterns such as syntax or token types rather than clean topics [4]; labels like "numbers" or "verbs" in Figure 3 are only illustrative.

---

## 5. A Worked Example: One MoE Layer

To see how a mixture of experts operates, we follow one MoE layer through a small example. Depending on each token, the layer selects which experts the token should be routed to.

### Step 1 — The input

We start with an input matrix of size $`(4, 8)`$: four tokens, *"The next day is"*, each with 8 dimensions.

```math
X \in \mathbb{R}^{4 \times 8}
```

### Step 2 — Pass the input through the experts

We pass this input matrix to an MoE layer with **3 experts**. Each expert is just a neural network — an FFN — so each one maps $`(4, 8)`$ to $`(4, 8)`$.

<p align="center"><img src="./images/fig6_input_through_experts.png" width="100%"/></p>

<p align="center"><sub><b>Figure 6.</b> The input matrix passed through experts E1, E2 and E3 gives three expert output matrices, each (4, 8).</sub></p>

- When we pass the input matrix through these 3 experts, we get **3 expert output matrices**.
- The challenge is to figure out **how to merge** these three expert output matrices so that we get a single $`(4, 8)`$ output.
- Figure 6 shows every expert processing every token, to make the shapes clear. In a real MoE layer, each token is sent **only** to its chosen experts (Step 3); the result is the same, as Section 6 verifies.

### Step 3 — Sparsity: how many experts per token?

The first decision is **how many** experts each token is sent to. Ideally, since there are 3 experts, every token could be routed to all 3. However, every token is sent to only a **selected number** of experts, $`k`$. This is **sparsity**: choosing how many experts we want to route every token to.

<p align="center"><img src="./images/fig7_sparsity_top_k.png" width="80%"/></p>

<p align="center"><sub><b>Figure 7.</b> With k = 2, the token “The” is routed to E2 and E3; E1 is not used for this token.</sub></p>

Let us decide that every token is routed to **only 2 experts**: $`k = 2`$.

### Step 4 — The router: which experts, and how much weight?

Once we have decided how many experts each token is assigned to, two questions remain:

1. **Which** 2 experts should the token be routed to?
2. **How much weight** should be given to each of those 2 experts?

One matrix answers both: the **routing matrix** $`W_r`$. It has one row per input dimension and one column per expert, so it is $`(8, 3)`$:

```math
S = X \, W_r: \;(4, 8) \cdot (8, 3) = (4, 3)
```

<p align="center"><img src="./images/fig8_routing_matrix.png" width="85%"/></p>

<p align="center"><sub><b>Figure 8.</b> The input matrix times the trainable routing matrix gives the expert selector matrix: one score per token per expert.</sub></p>

- $`S`$ is the **expert selector matrix**: every row is a token, and every column corresponds to one expert.
- $`W_r`$ is learned during training along with the rest of the model.

Now we see how the expert selector matrix answers the two questions. Suppose it holds these scores:

| | E1 | E2 | E3 |
|---|---|---|---|
| The | 1 | 5 | 4 |
| next | 8 | 0 | 2 |
| day | 2 | 3 | 5 |
| is | 4 | 2 | 4 |

<p align="center"><img src="./images/fig9_topk_mask_softmax.png" width="100%"/></p>

<p align="center"><sub><b>Figure 9.</b> Keep the 2 largest scores in each row, replace the rest with −∞, and apply softmax. The result is the expert selector weight matrix: every row sums to 1, with zeros for the unused expert.</sub></p>

**Select top-$`k`$.** Since we keep only 2 experts per token, every row of the selector matrix keeps only its **2 largest** values. This answers question 1.

**Mask with $`-\infty`$.** We retain the values we want in each row and replace the others with $`-\infty`$.

**Apply softmax.** Softmax normalises each row so that it sums to 1, and $`e^{-\infty} = 0`$, so the unused expert gets exactly zero weight. This answers question 2:

```math
G = \mathrm{softmax}\bigl( \mathrm{TopK}(S, k) \bigr), \qquad \mathrm{TopK}(S, k)_{ti} = \begin{cases} S_{ti} & \text{if } S_{ti} \text{ is among the } k \text{ largest in row } t \\ -\infty & \text{otherwise} \end{cases}
```

For the first token, *"The"*, the kept scores are 5 and 4:

```math
g_{E2} = \frac{e^{5}}{e^{5} + e^{4}} = \frac{1}{1 + e^{-1}} \approx 0.731, \qquad g_{E3} = \frac{e^{4}}{e^{5} + e^{4}} \approx 0.269
```

The full **expert selector weight matrix** $`G`$, $`(4, 3)`$:

| | E1 | E2 | E3 | Experts used |
|---|---|---|---|---|
| The | 0 | 0.731 | 0.269 | E2, E3 |
| next | 0.998 | 0 | 0.002 | E1, E3 |
| day | 0 | 0.119 | 0.881 | E2, E3 |
| is | 0.5 | 0 | 0.5 | E1, E3 |

- Softmax depends only on the **difference** between the two kept scores: a gap of 1 gives 0.73 / 0.27, a gap of 6 gives almost all the weight to one expert, and equal scores give 0.5 / 0.5.
- *"is"* has a tie for the first place (4 and 4), so both are kept; when ties cross the $`k`$-th place, implementations break them by index.

### Step 5 — Merge the expert outputs

Once we have the expert selector weight matrix, we merge the expert output matrices from Step 2 by giving each one the weight the router assigned.

### Step 6 — The output for one token

Look at the first token, *"The"*. Its row of $`G`$ shows that experts 2 and 3 are activated, with weights 0.731 and 0.269. As a result, we only look at expert output matrices 2 and 3.

<p align="center"><img src="./images/fig10_one_token_output.png" width="100%"/></p>

<p align="center"><sub><b>Figure 10.</b> The output for “The”: the first row of expert output 2, times 0.73, plus the first row of expert output 3, times 0.27.</sub></p>

- Multiply the **first row of expert output 2** by 0.731.
- Multiply the **first row of expert output 3** by 0.269.
- **Add** the two together: this gives the output vector for the first token, *"The"*, of shape $`(1, 8)`$.

```math
\mathbf{y}_{\text{The}} = 0.731 \, E_2(\mathbf{x}_{\text{The}}) + 0.269 \, E_3(\mathbf{x}_{\text{The}})
```

### Step 7 — The output for all tokens

The same operation is performed for every token. This gives the $`(4, 8)`$ output when the input matrix passes through the MoE layer.

<p align="center"><img src="./images/fig11_batch_output.png" width="100%"/></p>

<p align="center"><sub><b>Figure 11.</b> Each row of the output is that token’s own weighted sum of two expert outputs. Together they form the (4, 8) output of the MoE layer.</sub></p>

In general, for a token $`\mathbf{x}`$ and $`N`$ experts:

```math
\mathbf{y} = \sum_{i=1}^{N} g_i(\mathbf{x}) \, E_i(\mathbf{x}), \qquad g_i(\mathbf{x}) = 0 \text{ unless } i \text{ is one of the } k \text{ chosen experts}
```

Because $`g_i = 0`$ for the unchosen experts, their outputs never need to be computed. Here each token runs 2 of the 3 experts: 8 expert evaluations instead of 12. With 64 experts and $`k = 2`$, it would be 2 instead of 64.

---

## 6. Verifying the Layer in NumPy

The check below reproduces the selector weights of Step 4, then builds a small MoE layer with 3 random experts, each an FFN $`8 \to 32 \to 8`$. It computes the output twice: once by running **every** expert on every token and weighting by $`G`$, and once by running **only** the 2 chosen experts per token.

```python
import numpy as np

# expert-selector matrix (router scores) for "The next day is", 3 experts
scores = np.array([[1., 5., 4.],
                   [8., 0., 2.],
                   [2., 3., 5.],
                   [4., 2., 4.]])
k = 2

# keep the top-k scores in each row, set the rest to -inf, then softmax
top = np.argsort(-scores, axis=1, kind="stable")[:, :k]
masked = np.full_like(scores, -np.inf)
np.put_along_axis(masked, top, np.take_along_axis(scores, top, 1), 1)
weights = np.exp(masked - masked.max(1, keepdims=True))
weights /= weights.sum(1, keepdims=True)
print("experts per token:", (top + 1).tolist())
print("weights:\n", weights.round(3))

# a full MoE layer: 3 experts, each an FFN 8 -> 32 -> 8
rng = np.random.default_rng(0)
d, h, n_exp = 8, 32, 3
W1 = rng.standard_normal((n_exp, d, h)) * 0.1
W2 = rng.standard_normal((n_exp, h, d)) * 0.1
expert = lambda e, x: np.maximum(x @ W1[e], 0) @ W2[e]

X = rng.standard_normal((4, d))                  # input matrix (4, 8)
dense = sum(weights[:, [e]] * expert(e, X) for e in range(n_exp))   # all experts run

sparse = np.zeros_like(X)                        # only the chosen experts run
for t in range(4):
    for e in top[t]:
        sparse[t] += weights[t, e] * expert(e, X[t])
print("output shape:", sparse.shape)
print("sparse == dense:", np.allclose(sparse, dense))
print("expert calls: dense", 4 * n_exp, "vs sparse", 4 * k)
```

```
experts per token: [[2, 3], [1, 3], [3, 2], [1, 3]]
weights:
 [[0.    0.731 0.269]
 [0.998 0.    0.002]
 [0.    0.119 0.881]
 [0.5   0.    0.5  ]]
output shape: (4, 8)
sparse == dense: True
expert calls: dense 12 vs sparse 8
```

- The weights match the table of Step 4 exactly.
- Running only the chosen experts gives the **same** output as running all of them, while making 8 expert calls instead of 12. This equality is what makes sparsity free: skipping an expert loses nothing, because its weight is zero.

---

## 7. Design Choices in Practice

The worked example uses the simplest form of routing. Real MoE models differ in a few choices:

| Choice | Worked example | Common alternatives |
|---|---|---|
| Order of softmax and top-$`k`$ | top-$`k`$, then softmax over the $`k`$ kept scores (as in Mixtral [4]) | softmax over all experts, then top-$`k`$ (Switch Transformer [2], DeepSeek-V2 [5]) |
| Number of active experts $`k`$ | 2 | 1 in Switch Transformer [2]; 6 routed experts in DeepSeek-V2 [5]; 8 in DeepSeek-V3 [3] |
| Expert size | full FFN | many small, **fine-grained** experts plus **shared** experts that every token uses (DeepSeekMoE [6]) |
| Gating function | softmax | sigmoid scores, normalised over the chosen experts (DeepSeek-V3 [3]) |

- The choice of order matters: taking softmax first makes the kept weights sum to **less** than 1, which DeepSeek-V2 leaves as is, while Mixtral renormalises over the $`k`$ chosen experts.
- Fine-grained and shared experts are the heart of DeepSeek's design and are the subject of Topic 18.

There are **two major issues** with MoE models that this simple design does not address:

1. **Unequal expert use.** Nothing stops the router from sending most tokens to the same few experts. Those experts get trained more, become better, and attract even more tokens, while the others are left unused. An **auxiliary loss** is added during training to discourage this.
2. **Load balancing.** In practice each expert can process only a limited number of tokens per batch (its **capacity**). If too many tokens choose the same expert, some must be dropped or rerouted.

Both are the subject of Topic 17.

---

## Key Technical Observations

1. **The FFN holds most of a block's parameters**: about 4.7M per block for $`d = 768`$, about twice as many as attention.
2. **An MoE layer replaces the FFN with $`N`$ experts and a router**; the rest of the block is unchanged.
3. **Sparsity is the central idea**: each token activates only $`k`$ of the $`N`$ experts.
4. **Parameters stored grow with $`N`$, computation per token grows with $`k`$** — hence total vs active parameters (671B vs 37B in DeepSeek-V3).
5. **Every layer has its own experts and router**, and every token is routed independently.
6. **The router is one trainable matrix**, $`W_r \in \mathbb{R}^{d \times N}`$, producing a score per token per expert.
7. **Top-$`k`$, a $`-\infty`$ mask and softmax** turn the scores into weights that sum to 1, with exact zeros for unused experts.
8. **The output of each token is a weighted sum** of its $`k`$ chosen expert outputs.
9. **Running only the chosen experts gives exactly the same output** as running all experts and masking, at a fraction of the cost.
10. **Uneven expert use and limited capacity** are the two problems left open, addressed in Topic 17.

---

## References

References are listed in IEEE numeric format.

| # | Authors | Title | Venue | Year |
|---|---|---|---|---|
| 1 | N. Shazeer, A. Mirhoseini, K. Maziarz, A. Davis, Q. Le, G. Hinton, J. Dean | Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer | *ICLR* | 2017 |
| 2 | W. Fedus, B. Zoph, N. Shazeer | Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity | *JMLR* | 2022 |
| 3 | DeepSeek-AI | DeepSeek-V3 Technical Report | *arXiv:2412.19437* | 2024 |
| 4 | A. Q. Jiang et al. | Mixtral of Experts | *arXiv:2401.04088* | 2024 |
| 5 | DeepSeek-AI | DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model | *arXiv:2405.04434* | 2024 |
| 6 | D. Dai et al. | DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models | *ACL* | 2024 |

---

## Files in This Directory

| File | Description |
|------|-------------|
| `README.md` | This document — conceptual summary and reader entry point |
| `Topic16_MixtureOfExperts.docx` | Primary artifact (v1.0) — technical report: title page, abstract, contents, 7 sections, 11 embedded figures, IEEE references |
| `Topic16_MixtureOfExperts.pdf` | PDF version of the report |
| `images/` | The 11 figures used in this README and the report |

---

## Navigation

**Previous:** &nbsp; [Topic 15 — DeepSeek MLA + Decoupled RoPE](../15_deepseek_mla_rope/README.md) &nbsp;·&nbsp; *Stage 3 complete*

**Next:** &nbsp; [Topic 17 — MoE Load-Balancing Techniques](../17_moe_load_balancing/README.md) &nbsp;·&nbsp; *Auxiliary loss and expert capacity*

---

<div align="center">

**DeepSeek from Scratch**  
A technical report series rebuilding the key ideas behind DeepSeek-V2 / V3 from first principles.

**Shiva Kiran Dadishetty** &nbsp;·&nbsp; Independent Research &nbsp;·&nbsp; Texas, USA  
[github.com/shivakiran-ai/deepseek-from-scratch](https://github.com/shivakiran-ai/deepseek-from-scratch)

*Document version 1.0 &nbsp;·&nbsp; Last updated December 2026*

<img width="100%" src="https://capsule-render.vercel.app/api?type=waving&color=0:1A56A0,100:0D3B6E&height=80&section=footer"/>

</div>
