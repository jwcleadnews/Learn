import torch
from torch.nn import Conv2d, MaxPool2d, Flatten, Linear,Sequential
class Tudui(torch.nn.Module):
    def __init__(self):
        super(Tudui, self).__init__()
        self.moudle1 = Sequential(
            Conv2d(3, 32, 5, padding=2),
            MaxPool2d(kernel_size=2),
            Conv2d(32, 32, 5, padding=2),
            MaxPool2d(kernel_size=2),
            Conv2d(32, 64, 5, padding=2),
            MaxPool2d(kernel_size=2),
            Flatten(),
            Linear(1024, 64),
            Linear(64, 10)
        )
    def forward(self, input):
        output = self.moudle1(input)
        return output