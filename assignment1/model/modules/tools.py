import torch
import torch.nn as nn
import math

# 数值稳定的softmax
def softmax(x):
    x = x - torch.max(x, dim=-1, keepdim=True).values
    return torch.exp(x)/torch.sum(torch.exp(x), dim=-1, keepdim=True)

def log_softmax(x):
    x = x - torch.max(x, dim=-1, keepdim=True).values
    return x - torch.log(torch.sum(torch.exp(x), dim=-1, keepdim=True))

# 数值稳定的交叉熵
def cross_entropy(logits, targets):
    # targets 是正确 Token 的 ID，最终返回平均损失
    # logits (B, S, V), targets (B, S)
    log_probs = log_softmax(logits)
    # 只有正确token ID的目标概率为1，其余为0，因此直接用targets位置算就可以，其余即使算出来也都是0
    index = targets.unsqueeze(-1)
    # gather用于沿指定维度按索引取数据
    selected = log_probs.gather(-1, index)
    loss = -selected.mean()
    return loss

def cosine_lr_scheduler(step, max_lr, min_lr, warmup_steps, decay_end_step):
    # 返回当前 step 的 lr
    if step < warmup_steps:
        return step * max_lr / warmup_steps

    elif step <= decay_end_step:
        # y = a * cos(omega * (x - phi)) + b
        b = (max_lr + min_lr) / 2
        a = (max_lr - min_lr) / 2
        omega = math.pi / (decay_end_step - warmup_steps)
        phi = warmup_steps
        return a * math.cos(omega * (step-phi)) + b

    else:
        return min_lr

@torch.no_grad()
def gradient_clipping(params, max_norm, eps=1e-6):
    params = [param for param in params if param.grad is not None]
    if not params:
        return
    norm = params[0].new_zeros(())
    for param in params:
        norm += torch.sum(param.grad**2)
    norm = torch.sqrt(norm)
    if norm > max_norm:
        for param in params:
            param.grad *= max_norm / (norm+eps)

if __name__ == "__main__":
    # test_logits = torch.tensor([[1., 1],[2,2],[3,3]])
    # test_targets = torch.tensor([1,0,1])
    # print(cross_entropy(test_logits, test_targets))
    print(cosine_lr_scheduler(math.pi/2, 1, -1, 0, math.pi))
