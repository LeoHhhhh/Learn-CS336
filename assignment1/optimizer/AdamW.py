import torch
import math

class AdamW(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            # param_groups 保存的是模型中原来的参数对象，所以修改它们就会直接更新模型
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]
            for param in group["params"]:
                # param 是一整个参数张量，不是其中的单个数字
                if param.grad is None:
                    continue
                g = param.grad
                state = self.state[param] # state是父类提供的属性，管理所有参数的状态
                # 初始化 state 状态，t m v要保存以下一步使用
                if not state:
                    state["t"] = 0 # 轮次
                    state["m"] = torch.zeros_like(param) # 与param形状相同，因为每个分量都要记录历史
                    state["v"] = torch.zeros_like(param)

                # 轮次 +1
                state["t"] += 1
                t = state["t"]

                # 一阶动量
                m = beta1 * state["m"] + (1-beta1) * g
                state["m"] = m
                # 二阶动量
                v = beta2 * state["v"] + (1-beta2) * g**2
                state["v"] = v

                # 学习率修正
                alpha = lr * (math.sqrt((1-beta2**t))/(1-beta1**t))

                # 参数更新
                param -= alpha * (m/(torch.sqrt(v)+eps)) # 原地更新

                # 权重衰减
                param -= lr * weight_decay * param
