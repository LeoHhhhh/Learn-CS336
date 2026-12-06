# 训练数据采样函数
import random
import numpy as np
import torch
def get_batch(token_ids, batch_size, context_length, device):
    # token_ids (N,)
    # 随机取batch_size个位置，每个位置取context_length+1个token
    # 窗口错开一位构造x y
    positions = []
    for _ in range(batch_size):
        positions.append(random.randint(0, len(token_ids)-context_length-1))
    x = []
    y = []
    for position in positions:
        x.append(token_ids[position:position+context_length])
        y.append(token_ids[position+1:position+context_length+1])
    x = torch.tensor(np.stack(x), device=device, dtype=torch.long)
    y = torch.tensor(np.stack(y), device=device, dtype=torch.long)

    return x, y

if __name__ == "__main__":
    print(get_batch([0,1,2,3,4,5],2,3,'mps'))
