import torch
import torchvision
from numpy.ma.core import reshape
from torch import nn
from torch.nn import MaxPool2d
from torch.utils.tensorboard import SummaryWriter

writer = SummaryWriter("../logs")
dataset = torchvision.datasets.CIFAR10(root='D:\project\PythonProject\learnPytorch\dataset2', train=True, download=True, transform=torchvision.transforms.ToTensor())
dataloader = torch.utils.data.DataLoader(dataset, batch_size=64)
input = torch.tensor([[1,2,0,3,1],
                      [0,1,2,3,1],
                      [1,2,1,0,0],
                      [5,2,3,1,1],
                      [2,1,0,1,1]],dtype=torch.float32)
input = torch.reshape(input,(-1,1,5,5))
class Tudui(torch.nn.Module):
    def __init__(self):
        super(Tudui, self).__init__()
        self.maxpool = MaxPool2d(kernel_size=3,ceil_mode=True)#Maxpool要求输入四维张量，所以前面要调整shape，否则报错
    def forward(self, x):
        output = self.maxpool(x)
        return output
tudui = Tudui()
step = 0
#output = tudui(input)
#print(output)
for data in dataloader:
    inputs, targets = data
    writer.add_images("inputs", inputs, step)
    inputs = tudui.maxpool(inputs)
    writer.add_images("maxpool",inputs,step)
    step += 1
writer.close()