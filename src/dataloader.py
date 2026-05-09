import torch
import torchvision
from torch.utils.tensorboard import SummaryWriter

test_dataset = torchvision.datasets.CIFAR10(root='./dataset2',download=True,train=False,transform=torchvision.transforms.ToTensor())
test_loader = torch.utils.data.DataLoader(dataset=test_dataset,batch_size=64,shuffle=True,drop_last=True)

writer = SummaryWriter("../logs")
for epoch in range(2):
    step = 0
    for data in test_loader:
        images,targets = data
        writer.add_images(f'eppoch_{epoch}',images,step)
        step+=1
writer.close()