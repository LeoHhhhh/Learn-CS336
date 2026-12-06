import torch
import torch.nn as nn
from model.modules.LinearModel import Linear

"""实现SwiGLU FFN"""

class SwiGLU_FFN(nn.Module):
    def __init__(self, d_model, d_ffn=None, device=None, dtype=None):
        super().__init__()
        self.d_ffn = int(8/3 * d_model) if d_ffn is None else d_ffn
        self.gate_up = Linear(d_model, self.d_ffn, device, dtype)
        self.value_up = Linear(d_model, self.d_ffn, device, dtype)
        self.down = Linear(self.d_ffn, d_model, device, dtype)

    def silu(self, x):
        return x * torch.sigmoid(x)

    def forward(self, x):
        # up和down都是层，需要通过...(x)调用它的forward
        gated = self.silu(self.gate_up(x)) * (self.value_up(x))
        res = self.down(gated)
        return res

if __name__ == "__main__":
    swiglu = SwiGLU_FFN(10, device='cpu', dtype=torch.float32)
    test_input = torch.randn(size=(5,10))
    print(swiglu(test_input))
