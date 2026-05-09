import torch
import torchvision
from torch.utils.tensorboard import SummaryWriter

test_dataset = torchvision.datasets.CIFAR10(root='D:\project\PythonProject\learnPytorch\dataset2',train=False,transform=torchvision.transforms.ToTensor(),download=True)
dataloader = torch.utils.data.DataLoader(dataset=test_dataset,batch_size=64)
class Tudui(torch.nn.Module):
    def __init__(self):
        super(Tudui,self).__init__()
        self.conv = torch.nn.Conv2d(in_channels=3,out_channels=6,kernel_size=3,stride=1,padding=0)
    def forward(self, x):
        x = self.conv(x)
        return x
tudui = Tudui()
step = 0
writer = SummaryWriter("../logs")
for data in dataloader:
    inputs,targets = data
    outputs = tudui(inputs)
    writer.add_images("inputs",inputs,step)
    outputs = torch.reshape(outputs,(-1,3,30,30))
    writer.add_images("outputs",outputs,step)
    step += 1
writer.close()