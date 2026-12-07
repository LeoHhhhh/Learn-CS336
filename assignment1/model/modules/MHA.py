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

    def forward(self, x, *, past_key_value=None, use_cache=False):
        # x (B, S_new, d_model) 未拆分的隐藏状态
        B, S_new, d_model = x.shape
        assert d_model == self.d_model
        # 判断是否有历史 KV
        if past_key_value is None:
            S_past = 0
        else:
            K_past, V_past = past_key_value
            S_past = K_past.shape[-2]
        # 计算当前的 Q K V
        Q = self.wq(x)
        K_new = self.wk(x)
        V_new = self.wv(x)
        # 拆分头，交换维度
        Q = Q.reshape((B, S_new, self.num_head, self.d_head)).transpose(1,2) # (B, H, S_new, d_head)
        K_new = K_new.reshape((B, S_new, self.num_head, self.d_head)).transpose(1,2)
        V_new = V_new.reshape((B, S_new, self.num_head, self.d_head)).transpose(1,2)
        assert Q.shape == (B, self.num_head, S_new, self.d_head)
        # 位置编码
        positions = torch.arange(start=S_past, end=S_past+S_new, device=x.device)
        Q = self.rope(Q, token_positions=positions)
        K_new = self.rope(K_new, token_positions=positions)

        # 拼接KV
        if past_key_value is None:
            K_all = K_new
            V_all = V_new
        else:
            K_all = torch.cat([K_past, K_new], dim=-2)
            V_all = torch.cat([V_past, V_new], dim=-2)
            assert K_all.shape == (B, self.num_head, S_past+S_new, self.d_head)

        # 注意力得分
        scores = Q @ K_all.transpose(-1,-2)/math.sqrt(self.d_head) # (B, H, S, S_past+S_new)
        causal_mask = torch.ones(S_new, S_past+S_new, dtype=torch.bool, device=x.device).triu(diagonal=S_past+1)
        scores = scores.masked_fill(causal_mask, float("-inf")) # masked_fill负责把True的位置替换成特定值
        attn = softmax(scores) @ V_all
        assert attn.shape == (B, self.num_head, S_new, self.d_head)
        # 合并每个注意力头的分数
        attn = attn.transpose(1,2).reshape((B, S_new, self.d_model))
        output = self.wo(attn)
        if use_cache:
            return output, (K_all, V_all)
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
