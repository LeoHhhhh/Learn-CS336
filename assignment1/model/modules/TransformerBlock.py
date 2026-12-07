import torch
import torch.nn as nn
from model.modules.RMSNorm import RMSNorm
from model.modules.MHA import MultiHeadAttention
from model.modules.SwiGLU import SwiGLU_FFN

class TransformerBlock(nn.Module):
    def __init__(self, d_model, num_head, max_seq_len, d_ffn=None, device=None, dtype=None):
        super().__init__()
        self.device = device
        self.dtype = dtype
        self.d_model = d_model
        self.num_head = num_head
        self.max_seq_len = max_seq_len
        self.d_ffn = d_ffn
        self.rms_bef_attn = RMSNorm(self.d_model, device=self.device, dtype=self.dtype)
        self.attn_block = MultiHeadAttention(self.num_head, self.d_model, self.max_seq_len, device=self.device, dtype=self.dtype)
        self.rms_bef_ffn = RMSNorm(self.d_model, device=self.device, dtype=self.dtype)
        self.swiglu_ffn = SwiGLU_FFN(self.d_model, d_ffn=self.d_ffn, device=self.device, dtype=self.dtype)


    def forward(self, x, *, past_key_value=None, use_cache=False):
        # 带残差连接的 transformer block
        # 记录首次残差
        residual = x
        # RMSNorm + attn
        attn_input = self.rms_bef_attn(x)
        attn_result = self.attn_block(attn_input, past_key_value=past_key_value, use_cache=use_cache)
        if use_cache:
            attn_output, cur_key_value = attn_result
        else:
            attn_output = attn_result
        # 残差连接
        x = residual + attn_output

        # 第二次残差
        residual = x
        # SwiGLU_FFN
        x = self.swiglu_ffn(self.rms_bef_ffn(x))
        # 残差连接
        x += residual

        if use_cache:
            return x, cur_key_value
        else:
            return x


if __name__ == "__main__":
    # 从 assignment1 目录执行：python3 -m model.modules.TransformerBlock
    import math

    block = TransformerBlock(d_model=2, num_head=1, max_seq_len=2, d_ffn=1)
    # 仅为本例方便手算设置 eps=0；类的默认 eps 保持不变。
    # 本例两次归一化的输入均非零。
    block.rms_bef_attn.eps = 0.0
    block.rms_bef_ffn.eps = 0.0
    with torch.no_grad():
        block.rms_bef_attn.weight.fill_(1.0)
        block.rms_bef_ffn.weight.fill_(1.0)
        # Q=K=0，因此 RoPE 后仍为零，可见位置的注意力权重相等。
        block.attn_block.wq.weight.zero_()
        block.attn_block.wk.weight.zero_()
        block.attn_block.wv.weight.copy_(torch.eye(2))
        block.attn_block.wo.weight.copy_(torch.eye(2))
        # FFN：对 [u,v]，gate 取 u、value 取 v，down 将结果复制成两维。
        # 因此 FFN([u,v]) = [SiLU(u)*v, SiLU(u)*v]。
        block.swiglu_ffn.gate_up.weight.copy_(torch.tensor([[1.0, 0.0]]))
        block.swiglu_ffn.value_up.weight.copy_(torch.tensor([[0.0, 1.0]]))
        block.swiglu_ffn.down.weight.copy_(torch.tensor([[1.0], [1.0]]))

    test_input = torch.tensor([[[1.0, 1.0], [1.0, -1.0]]])  # (B=1,S=2,D=2)

    # 手算：
    # 1. 两个输入向量的 RMS 都为 1，第一次 RMSNorm 不改变输入。
    # 2. 因果注意力权重为 [[1,0],[1/2,1/2]]，MHA 输出 [[1,1],[1,0]]。
    # 3. 第一条残差得到 y = [[2,2],[2,-1]]。
    # 4. 第二次 RMSNorm 得到 [[1,1],[4/sqrt(10),-2/sqrt(10)]]。
    # 5. FFN 输出分别为 [a,a] 和 [b,b]，其中：
    #    a = SiLU(1)*1 = sigmoid(1)
    #    b = SiLU(4/sqrt(10))*(-2/sqrt(10)) = -0.8*sigmoid(4/sqrt(10))。
    # 6. 加上第二条残差，输出 [[2+a,2+a],[2+b,-1+b]]。
    a = 1.0 / (1.0 + math.exp(-1.0))
    b = -0.8 / (1.0 + math.exp(-4.0 / math.sqrt(10.0)))
    expected = torch.tensor([[[2.0 + a, 2.0 + a], [2.0 + b, -1.0 + b]]])

    with torch.no_grad():
        attention_output = block.attn_block(block.rms_bef_attn(test_input))
        after_attention = test_input + attention_output
        ffn_input = block.rms_bef_ffn(after_attention)
        ffn_output = block.swiglu_ffn(ffn_input)
        actual = block(test_input)

    torch.testing.assert_close(
        after_attention, torch.tensor([[[2.0, 2.0], [2.0, -1.0]]]), rtol=0, atol=0
    )
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    print("输入：\n", test_input[0])
    print("MHA 输出：\n", attention_output[0])
    print("第一条残差后：\n", after_attention[0])
    print("第二次 RMSNorm 后：\n", ffn_input[0])
    print("SwiGLU 输出：\n", ffn_output[0])
    print("Block 实际输出：\n", actual[0])
    print("手算预期输出：\n", expected[0])
    print("手算案例检查通过")
