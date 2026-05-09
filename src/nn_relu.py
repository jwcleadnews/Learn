import torch
from torchvision import transforms

input = torch.tensor([[1,-0.5],
                      [-1,3]])
input = torch.reshape(input,(-1,1,2,2))
class Tudui(torch.nn.Module):
    def __init__(self):
        super(Tudui, self).__init__()
        self.relu = torch.nn.ReLU()
    def forward(self, input):
        output = self.relu(input)#还有sigmoid可以用，套路与池化和最大化一样
        return output
tuudi = Tudui()
output = tuudi(input)
print(output)