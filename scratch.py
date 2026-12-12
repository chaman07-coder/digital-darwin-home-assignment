"""
LoRALinear layer implemented from scratch (plain PyTorch).
At most 50 lines of core logic as required.
"""
import torch
import torch.nn as nn
import math


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base = base
        # freeze base weights
        for p in self.base.parameters():
            p.requires_grad = False

        in_features = base.in_features
        out_features = base.out_features
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r

        # A: r x in_features (random), B: out_features x r (zero)
        self.lora_A = nn.Parameter(torch.randn(r, in_features) * (1.0 / math.sqrt(r)))
        self.lora_B = nn.Parameter(torch.zeros(out_features, r))
        self.merged = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        result = self.base(x)
        if not self.merged and self.r > 0:
            # (alpha/r) * x @ A.T @ B.T
            lora_out = (x @ self.lora_A.T) @ self.lora_B.T
            result = result + self.scaling * lora_out
        return result

    def merge(self):
        if self.merged or self.r == 0:
            return
        # delta_W = (alpha/r) * B @ A
        delta = self.scaling * (self.lora_B @ self.lora_A)
        self.base.weight.data += delta
        self.merged = True

    def unmerge(self):
        if not self.merged or self.r == 0:
            return
        delta = self.scaling * (self.lora_B @ self.lora_A)
        self.base.weight.data -= delta
        self.merged = False


# -------------------- tests --------------------
def test_lora_linear():
    torch.manual_seed(0)
    base = nn.Linear(16, 32, bias=False)
    layer = LoRALinear(base, r=4, alpha=8.0)

    x = torch.randn(2, 16)
    y1 = layer(x)

    # merge should not change output
    layer.merge()
    y2 = layer(x)
    assert torch.allclose(y1, y2, atol=1e-5), "merge changed output"

    # unmerge restores original behaviour
    layer.unmerge()
    y3 = layer(x)
    assert torch.allclose(y1, y3, atol=1e-5), "unmerge failed"

    # merged layer must not add LoRA twice
    layer.merge()
    y4 = layer(x)
    assert torch.allclose(y1, y4, atol=1e-5), "double application after merge"

    print("All LoRALinear tests passed.")


if __name__ == "__main__":
    test_lora_linear()
