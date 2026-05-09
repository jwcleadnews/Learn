import torchvision
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms
from PIL import Image

writer = SummaryWriter("../logs")
dataset_transform = transforms.Compose([transforms.ToTensor()])
train_set = torchvision.datasets.CIFAR10(root='./dataset2', train=True,transform=dataset_transform,download=True)
test_set = torchvision.datasets.CIFAR10(root='./dataset2', train=False,transform=dataset_transform,download=True)
#image,target = test_set[0]
#print(image)
#print(target)
#image.show()
for i in range(10):
    image,target = test_set[i]
    writer.add_image("dataset",image,i)
writer.close()
