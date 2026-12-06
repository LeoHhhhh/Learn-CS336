import torch
import torch.nn as nn
from model.modules.LinearModel import Linear
from model.modules.Embedding import Embedding
from model.modules.TransformerBlock import TransformerBlock
from model.modules.RMSNorm import RMSNorm

class TransformerLM(nn.Module):
    def __init__(self, num_layer, d_model, num_head, max_seq_len, vocab_size, device=None, dtype=None):
        super().__init__()
        self.num_layer = num_layer
        self.d_model = d_model
        self.num_head = num_head
        self.max_seq_len = max_seq_len
        self.vocab_size = vocab_size
        self.device = device
        self.dtype = dtype
        self.embedding_layer = Embedding(vocab_size=self.vocab_size, d_model=self.d_model, device=self.device, dtype=self.dtype)
        self.transformer_layers = nn.Sequential(
            *(TransformerBlock(d_model=self.d_model, num_head=self.num_head, max_seq_len=self.max_seq_len, d_ffn=None, device=self.device, dtype=self.dtype) for _ in range(self.num_layer))
        )
        self.final_rmsnorm = RMSNorm(d_model=self.d_model, device=self.device, dtype=self.dtype)
        self.to_logits = Linear(input_dim=self.d_model, output_dim=self.vocab_size, device=self.device, dtype=self.dtype)

    def forward(self, x):
        # 输入是分词后的整数 Token ID 张量，形状 (B, S)
        # 完整的前向过程，输出 logits
        # why 不做 softmax？让训练损失计算得更稳定，防止 log(0)
        embedded_tensor = self.embedding_layer(token_ids=x)
        hidden = self.transformer_layers(embedded_tensor)
        logits = self.to_logits(self.final_rmsnorm(hidden))

        return logits

if __name__ == "__main__":
    model = TransformerLM(num_layer=4, d_model=512, num_head=8, max_seq_len=4096, vocab_size=50257, device='mps', dtype=torch.float32)
    test_input = torch.tensor([[32661, 895, 2332, 677, 50013, 32]], device='mps')
    print(model(test_input))
