import torch
from torch import nn
class Tudui(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, input):
        output = input+1
        return output
tudui = Tudui()
x = torch.tensor(1.0)
y = tudui(x)#由于nnmoudle里有内置call函数，使forward像是魔法方法
print(y)