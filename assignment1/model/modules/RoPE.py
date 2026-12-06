import torch
import torch.nn as nn

"""为输入矩阵添加 RoPE 位置编码"""
# nn.Module 表示一个可以组合进模型的计算组件，不代表它必须有可训练参数
class RoPE(nn.Module):
    # register_buffer 动态注册属性，显式声明类型以便编辑器识别。
    cos_cache: torch.Tensor
    sin_cache: torch.Tensor

    def __init__(self, d_head, max_seq_len, theta=10000, device=None, dtype=None):
        super().__init__()
        assert d_head % 2 == 0, "模型维度必须是偶数"
        self.d_head = d_head
        self.theta = theta
        self.max_seq_len = max_seq_len
        # 注册为 buffer，就是告诉 PyTorch：这个张量属于模型，需要随模型一起管理，但它不是可训练参数
        cos_table, sin_table = self.build_cos_sin_cache()
        self.register_buffer("cos_cache", cos_table.to(device=device), persistent=False)
        self.register_buffer("sin_cache", sin_table.to(device=device), persistent=False)

    def build_cos_sin_cache(self):
        # 生成一张旋转角度表
        # 生成位置、各对的频率、旋转角度张量
        positions = torch.arange(start=0, end=self.max_seq_len)
        rotate_base = torch.arange(start=0, end=self.d_head//2)
        inv_freq = torch.pow(self.theta, - 2*rotate_base/self.d_head)

        # 每个位置与每个旋转频率的所有组合，广播相乘
        angles = positions[:,torch.newaxis] * inv_freq[torch.newaxis,:]
        sin_table = torch.sin(angles) # (seq_length, d_head//2)
        cos_table = torch.cos(angles) # (seq_length, d_head//2)
        return cos_table, sin_table

    def forward(self, x, token_positions):
        # 规定 x 的形状是 (batch_size, num_head, seq_length, d_head)
        # 对 x (...,d_head)应用旋转
        in_dtype = x.dtype
        x = x.to(torch.float32)
        d_head = x.shape[-1]
        cos = self.cos_cache[token_positions] # (seq_length or x序列长度, d_head//2)
        sin = self.sin_cache[token_positions]

        # token_positions 为 (B,S) 时，补上 head 维
        if token_positions.ndim == 2:
            cos = cos.unsqueeze(1)
            sin = sin.unsqueeze(1)

        # 拆分元素
        even = x[...,0::2] # (..., seq_length, d_head//2)
        odd = x[...,1::2]
        assert even.shape[-1] == d_head//2 and odd.shape[-1] == d_head//2
        # 分别计算旋转
        rotate_even = even * cos - odd * sin
        rotate_odd = even * sin + odd * cos
        # 还原形状 沿最后一个轴堆叠再展平
        paired = torch.stack((rotate_even, rotate_odd), dim=-1) # (...,S,D//2) -> (...,S,D//2,2)
        return paired.flatten(start_dim=-2).to(in_dtype)


if __name__ == "__main__":
    rope = RoPE(d_head=8,max_seq_len=6,device='cpu',dtype=torch.float32)
    test_input = torch.Tensor(torch.rand(size=(1,1,6,8)))
    test_positions = torch.arange(start=0,end=6)
    print(test_input)
    print(rope(test_input, test_positions))
