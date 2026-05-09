from torchvision import models
import torch
vgg16 = models.vgg16(weights = None)
#vgg16.classifier.add_module('linear',torch.nn.Linear(1000,10))
vgg16.classifier[6] = torch.nn.Linear(1000,10)
print(vgg16)