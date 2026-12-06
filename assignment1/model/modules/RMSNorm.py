import torch
import torch.nn as nn

"""沿输入最后一维进行 RMSNorm，输入输出形状均为 (..., d_model)。"""

class RMSNorm(nn.Module):
    def __init__(self, d_model, eps=1e-6, device=None, dtype=None):
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        factory_kwargs = {"device": device, "dtype": dtype}
        self.weight = nn.Parameter(torch.empty(size=(self.d_model,), **factory_kwargs))
        self.reset_parameters()

    def reset_parameters(self):
        # 初始化已有的缩放参数 self.weight
        nn.init.ones_(self.weight)

    def forward(self, x):
        # 沿最后一个维度归一化
        in_dtype = x.dtype
        x = x.to(torch.float32)
        rms = torch.sqrt(torch.sum(x**2, dim=-1, keepdim=True) / self.d_model + self.eps)
        return (self.weight * x / rms).to(in_dtype)


if __name__ == "__main__":
    norm = RMSNorm(d_model=10, device='cpu', dtype=torch.float32)
    test_input = torch.arange(start=1, end=21, step=1, dtype=torch.float32).reshape((1, 1, 2, 10))
    print(norm(test_input))
