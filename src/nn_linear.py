import torch
import torchvision
from torch import nn
from torch.utils.tensorboard import SummaryWriter

dataset = torchvision.datasets.CIFAR10(root='../dataset2', train=False, download=True, transform=torchvision.transforms.ToTensor())
dataloader = torch.utils.data.DataLoader(dataset, batch_size=64)
class Tudui(nn.Module):
    def __init__(self):
        super(Tudui, self).__init__()
        self.linear1 = nn.Linear(196608,10)
    def forward(self, input):
        output = self.linear1(input)
        return output
tudui = Tudui()
#writer = SummaryWriter("../logs")
for data in dataloader:
    images,targets = data
    print(images.shape)
    #output = torch.reshape(images,(1,1,1,-1))与下一行代码作用相同
    output = torch.flatten(images)
    print(output.shape)
    output = tudui.forward(output)
    print(output.shape)
