import torch
from torch.nn import L1Loss, MSELoss, CrossEntropyLoss

inputs = torch.tensor([1,2,3], dtype=torch.float)
target = torch.tensor([1,2,5], dtype=torch.float)
loss = L1Loss()
loss_MES = MSELoss()
output = loss(inputs,target)
output_MES = loss_MES(inputs,target)
print(output)
print(output_MES)

x = torch.tensor([0.1,0.2,0.3])
y = torch.tensor([1])
x = torch.reshape(x,(1,3))
loss_cross_entropy = CrossEntropyLoss()
result = loss_cross_entropy(x,y)
print(result)
