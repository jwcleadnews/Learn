import torch
from torchvision import models

vgg16 = models.vgg16(weights = None)
print(vgg16)
#保存模型结构，读取的时候不方便，容易报错
torch.save(vgg16,'vgg16_method1.pth')
moudle = torch.load('vgg16_method1.pth',weights_only=False)
print(moudle)
#保存参数（官方推荐）
torch.save(vgg16.state_dict(),'vgg16_method2.pth')
moudle = torch.load('vgg16_method2.pth',)
print(moudle)