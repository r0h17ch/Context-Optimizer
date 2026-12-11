import math
from torch import nn
import torch
import torch.nn.functional as F
class LinearLoraLayer(nn.Module):
    # No bias in LLama3 LinearLayer
    def __init__(self, in_features, out_features, r, weight=None):
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.scale = 2  # The alpha value is usually twice the rank
        self.lora_A = nn.Parameter(torch.zeros((in_features, r), device=self.weight.device, dtype=torch.bfloat16),
                                   requires_grad=True)
        self.lora_B = nn.Parameter(torch.zeros((r, out_features), device=self.weight.device, dtype=torch.bfloat16),
                                   requires_grad=True)
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    # Optional frozen alternate LoRA (coexistence training): plain tensors, not Parameters, so they
    # are never trained or saved. When `use_alt` is set, the layer runs with the alternate weights.
    alt_A = None
    alt_B = None
    use_alt = False

    def forward(self, x):
        result = F.linear(x, self.weight)
        if self.use_alt and self.alt_A is not None:
            result += self.scale * (x @ self.alt_A @ self.alt_B)
        else:
            result += self.scale * (x @ self.lora_A @ self.lora_B)
        return result

