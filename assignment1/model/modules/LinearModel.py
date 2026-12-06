import torch
import torch.nn as nn
import math

"""自定义线性层"""

class Linear(nn.Module):
    def __init__(self, input_dim, output_dim, device=None, dtype=None):
        super().__init__()
        factory_kwargs = {'device': device, 'dtype': dtype}
        # 要求权重是(output_dim, input_dim)形状
        self.weight = nn.Parameter(torch.empty(size=(output_dim, input_dim), **factory_kwargs))
        self.reset_parameters()

    def reset_parameters(self):
        sigma = math.sqrt(2.0/(self.weight.shape[0]+self.weight.shape[1]))
        nn.init.trunc_normal_(self.weight, mean=0.0, std=sigma, a=-3*sigma, b=3*sigma)

    def forward(self, x):
        return x @ self.weight.T

# 输入形状是(B, S, H, D)怎么办
if __name__ == "__main__":
    test_input = torch.Tensor([[[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],[[-1.0, -2.0], [-3.0, -4.0], [-5.0, -6.0]]]]) # (1, 2, 3, 2)
    input_dim = test_input.shape[-1]
    output_dim = 4
    linear_model = Linear(input_dim, output_dim, device='cpu', dtype=torch.float32)
    print(linear_model(test_input).shape)
