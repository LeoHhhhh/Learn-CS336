import torch
import torch.nn as nn
import math
from model.modules.LinearModel import Linear
from model.modules.tools import softmax
from model.modules.RoPE import RoPE

class MultiHeadAttention(nn.Module):
    def __init__(self, num_head, d_model, max_seq_len, device=None, dtype=None):
        super().__init__()
        assert d_model % num_head == 0
        self.d_model = d_model
        self.num_head = num_head
        self.d_head = d_model // num_head
        self.max_seq_len = max_seq_len
        self.wq = Linear(d_model, d_model, device, dtype)
        self.wk = Linear(d_model, d_model, device, dtype)
        self.wv = Linear(d_model, d_model, device, dtype)
        self.wo = Linear(d_model, d_model, device, dtype)
        self.rope = RoPE(self.d_head, self.max_seq_len, theta=10000, device=device, dtype=dtype)

    def forward(self, x):
        # x (B, S, d_model) 未拆分的隐藏状态
        B, S, d_model = x.shape
        assert d_model == self.d_model
        Q = self.wq(x)
        K = self.wk(x)
        V = self.wv(x)
        # 拆分头，交换维度
        Q = Q.reshape((B, S, self.num_head, self.d_head)).transpose(1,2)
        K = K.reshape((B, S, self.num_head, self.d_head)).transpose(1,2)
        V = V.reshape((B, S, self.num_head, self.d_head)).transpose(1,2)
        assert Q.shape == (B, self.num_head, S, self.d_head)
        # 位置编码
        positions = torch.arange(S, device=x.device)
        Q = self.rope(Q, token_positions=positions)
        K = self.rope(K, token_positions=positions)
        # 注意力得分
        scores = Q @ K.transpose(-1,-2)/math.sqrt(self.d_head)
        causal_mask = torch.ones(S, S, dtype=torch.bool, device=x.device).tril()
        scores = scores.masked_fill(~causal_mask, float("-inf")) # ~表示取反 masked_fill负责把True的位置替换成特定值
        attn = softmax(scores) @ V
        assert attn.shape == (B, self.num_head, S, self.d_head)
        # 合并每个注意力头的分数
        attn = attn.transpose(1,2).reshape((B, S, self.d_model))
        output = self.wo(attn)
        return output


if __name__ == "__main__":
    # 从 assignment1 目录执行：python3 -m model.modules.MHA
    torch.manual_seed(2026)
    mha = MultiHeadAttention(num_head=2, d_model=8, max_seq_len=16)
    # B=2、S=3、d_head=4，刻意让序列长度不同于每头维度。
    test_input = torch.randn(2, 3, 8, requires_grad=True)
    output = mha(test_input)

    assert output.shape == test_input.shape
    assert torch.isfinite(output).all()
    output.square().mean().backward()
    assert test_input.grad is not None
    assert torch.isfinite(test_input.grad).all()

    print("输入形状：", tuple(test_input.shape))
    print("输出形状：", tuple(output.shape))
    print("第一个样本的输出：\n", output[0].detach())
    print("前向计算、输出形状和输入梯度检查通过")
