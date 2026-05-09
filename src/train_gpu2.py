import torch
import torchvision
from torch.utils.tensorboard import SummaryWriter

from moudle import *          #把模型全部放在moudle文件里，便于查看，注意moudle文件必须与调用文件在同一目录下

#和第一种使用cuda方法其实差不多
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
train_dataset = torchvision.datasets.CIFAR10(root='D:\project\PythonProject\learnPytorch\dataset2', train=True,download=True,transform=torchvision.transforms.ToTensor())
test_dataset = torchvision.datasets.CIFAR10(root='D:\project\PythonProject\learnPytorch\dataset2', train=False,download=True,transform=torchvision.transforms.ToTensor())
train_length = len(train_dataset)
test_length = len(test_dataset)
#print(f"训练集数据长度是{train_length},测试集数据长度是{test_length}")
train_dataloader = torch.utils.data.DataLoader(train_dataset,batch_size=64,drop_last=True)
test_dataloader = torch.utils.data.DataLoader(test_dataset,batch_size=64,drop_last=True)
#创建网络模型
tudui = Tudui()
tudui = tudui.to(device)
#定义损失函数
loss_cross = torch.nn.CrossEntropyLoss()
loss_cross = loss_cross.to(device)
#定义优化器
learning_rate = 0.01
optimizer = torch.optim.SGD(tudui.parameters(), lr=learning_rate)
#记录一些模型参数
#训练次数
total_train_step = 0
#测试次数
total_test_step = 0
#训练轮数
epoch = 10
#添加tensorboard
writer = SummaryWriter("../logs")
#训练开始
for i in range(epoch):
    print(f"--------第{i+1}轮训练开始--------")
    tudui.train()
    for data in train_dataloader:
        images,targets = data
        images,targets = images.to(device),targets.to(device)
        outputs = tudui(images)
        optimizer.zero_grad()
        loss = loss_cross(outputs, targets)
        loss.backward()
        optimizer.step()
        total_train_step += 1
        if total_train_step % 100 == 0:
            print(f"训练次数为{total_train_step}时，loss为{loss.item()}")
            writer.add_scalar("train_loss", loss.item(), total_train_step)

    #测试步骤开始，测试要用with torch.no_grad()，否则每次测试都会计算梯度，导致模型变慢甚至崩溃
    total_test_loss = 0
    total_accuracy = 0
    tudui.eval()
    with torch.no_grad():
        for data in test_dataloader:
            images,targets = data
            images,targets = images.to(device),targets.to(device)
            outputs = tudui(images)
            loss = loss_cross(outputs, targets)
            total_test_loss += loss.item()
            accuracy = (outputs.argmax(1) == targets).sum()
            total_accuracy += accuracy.item()
    print(f"测试集上的总loss为{total_test_loss}")
    print(f"测试集上的总正确率是{total_accuracy/test_length}")
    writer.add_scalar("test_loss", total_test_loss, total_test_step)
    writer.add_scalar("test_accuracy", total_accuracy/test_length, total_test_step)
    total_test_step += 1
    torch.save(tudui.state_dict(),f"tudui_moudle{i}.pth")
    print("模型已保存")
writer.close()