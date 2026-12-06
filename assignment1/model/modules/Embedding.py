import torch
import torch.nn as nn

"""把整数 token ID 换成可训练的向量，固定分词器和规则，Embedding向量需要训练更新"""

class Embedding(nn.Module):
    def __init__(self, vocab_size, d_model, device=None, dtype=None):
        super().__init__()
        factory_kwargs = {'device': device, 'dtype': dtype}
        self.weights = nn.Parameter(torch.empty(size=(vocab_size, d_model), **factory_kwargs))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.trunc_normal_(self.weights, mean=0.0, std=1.0, a=-3.0, b=3.0)

    def forward(self, token_ids):
        return self.weights[token_ids]

if __name__ == "__main__":
    test_vocab_size = 10
    test_d_model = 10
    emb = Embedding(test_vocab_size, test_d_model, device='cpu', dtype=torch.float32)
    print(emb([5,6]))
