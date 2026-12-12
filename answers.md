# Section B – Theory Questions

**Model specs used**  
Hidden size \(d = 1536\), 28 layers, 12 query heads, 2 key/value heads, head size \(d_k = 128\), MLP intermediate size 8960, \(r = 8\), \(\alpha = 16\).  
LoRA is applied to the q, k, v, o, gate, up and down projections (no biases).

---

## Q1. Trainable LoRA parameters

For a linear layer of shape \((d_\text{out}, d_\text{in})\) the LoRA adapters are:
- \(A \in \mathbb{R}^{r \times d_\text{in}}\)
- \(B \in \mathbb{R}^{d_\text{out} \times r}\)

Number of parameters for one projection = \(r \cdot d_\text{in} + d_\text{out} \cdot r = r(d_\text{in} + d_\text{out})\).

| Projection | \(d_\text{in}\) | \(d_\text{out}\) | Params |
|------------|-----------------|------------------|--------|
| q          | 1536            | 1536             | \(8 \times (1536+1536) = 24{,}576\) |
| k          | 1536            | \(2 \times 128 = 256\) | \(8 \times (1536+256) = 14{,}336\) |
| v          | 1536            | 256              | \(14{,}336\) |
| o          | 1536            | 1536             | \(24{,}576\) |
| gate       | 1536            | 8960             | \(8 \times (1536+8960) = 83{,}968\) |
| up         | 1536            | 8960             | \(83{,}968\) |
| down       | 8960            | 1536             | \(8 \times (8960+1536) = 83{,}968\) |

**Per layer**  
\[
24{,}576 + 14{,}336 + 14{,}336 + 24{,}576 + 83{,}968 + 83{,}968 + 83{,}968 = 329{,}728
\]

**Total (28 layers)**  
\[
28 \times 329{,}728 = 9{,}232{,}384
\]

---

## Q2. Scaling factors

- Standard LoRA scaling factor: \(\dfrac{\alpha}{r} = \dfrac{16}{8} = 2\).
- rsLoRA factor: \(\dfrac{\alpha}{\sqrt{r}} = \dfrac{16}{\sqrt{8}} = \dfrac{16}{2\sqrt{2}} = \dfrac{8}{\sqrt{2}} = 4\sqrt{2} \approx 5.65685\).

---

## Q3. Attention scaling

We divide the attention scores by \(\sqrt{d_k}\) so that the variance of the dot-product stays \(O(1)\) when the entries of \(q\) and \(k\) are unit-variance. Without the scaling the softmax saturates (almost one-hot) for large \(d_k\).

For unit-variance independent entries the variance of a single \(q\cdot k\) is \(d_k\), therefore
\[
\text{std}(q\cdot k) = \sqrt{d_k} = \sqrt{128} = 8\sqrt{2} \approx 11.3137.
\]

---

## Q4. QLoRA storage & training precision

- **Stored in 4-bit**: the frozen base-model weights (normally the linear layers that receive LoRA adapters).
- **Trained in 16-bit (fp16 / bf16)**: the LoRA adapter matrices \(A\) and \(B\) (and any other trainable parameters such as layer-norm or biases if they are unfrozen).

**NF4 (NormalFloat 4-bit)** is a 4-bit quantisation format whose 16 quantisation levels are chosen so that the quantised values follow a normal distribution as closely as possible; this matches the empirical distribution of pre-trained weights better than uniform quantisation.

**Double quantisation** first quantises the weights to 4-bit (or 8-bit) and then quantises the quantisation constants (scales / zero-points) themselves to a lower bit-width (typically 8-bit). This reduces the memory overhead of the quantisation metadata.

