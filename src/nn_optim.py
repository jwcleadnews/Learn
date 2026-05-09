import torch
import torchvision
from torch.nn import Conv2d, Flatten, Linear, MaxPool2d, Sequential, CrossEntropyLoss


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
dataset = torchvision.datasets.CIFAR10(root='../dataset2', train=False, download=True, transform=torchvision.transforms.ToTensor())
dataloader = torch.utils.data.DataLoader(dataset, batch_size=1)
tudui = Tudui()
loss = CrossEntropyLoss()
optim = torch.optim.SGD(tudui.parameters(), lr=0.01)
for epoch in range(20):
    running_loss = 0.0
    for data in dataloader:
        optim.zero_grad()
        images,targets = data
        output = tudui(images)
        loss_cross = loss(output,targets)
        loss_cross.backward()
        optim.step()
        running_loss = loss_cross
    print(running_loss)