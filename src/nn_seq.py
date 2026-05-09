import torch
import torchvision
from torch import nn
from torch.nn import Conv2d, Flatten, Linear, MaxPool2d,Sequential
from torch.utils.tensorboard import SummaryWriter

dataset = torchvision.datasets.CIFAR10(root='../dataset2', train=False, download=True, transform=torchvision.transforms.ToTensor())
dataloader = torch.utils.data.DataLoader(dataset, batch_size=64)
class Tudui(torch.nn.Module):
    def __init__(self):
        super(Tudui, self).__init__()
        #self.conv1 = torch.nn.Conv2d(3, 32, 5,padding=2)
        #self.MaxPool1 = torch.nn.MaxPool2d(kernel_size=2)
        #self.conv2 = torch.nn.Conv2d(32, 32, 5,padding=2)
        #self.MaxPool2 = torch.nn.MaxPool2d(kernel_size=2)
        #self.conv3 = torch.nn.Conv2d(32, 64, 5,padding=2)
        #self.MaxPool3 = torch.nn.MaxPool2d(kernel_size=2)
        #self.faltten = torch.nn.Flatten()
        #self.linear1 = torch.nn.Linear(1024, 64)
        #self.linear2 = torch.nn.Linear(64, 10)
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
        #output = self.conv1(input)
        #output = self.MaxPool1(output)
        #output = self.conv2(output)
        #output = self.MaxPool2(output)
        #output = self.conv3(output)
        #output = self.MaxPool3(output)
        #output = self.faltten(output)
        #output = self.linear1(output)
        #output = self.linear2(output)
        output = self.moudle1(input)
        return output
tudui = Tudui()
#print(tudui)
input = torch.ones(64, 3, 32, 32)
output = tudui.forward(input)
print(output.size())
writer = SummaryWriter("../logs")
writer.add_graph(Tudui(), input)
writer.close()
