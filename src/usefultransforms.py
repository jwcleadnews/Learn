from PIL import Image
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms

writer = SummaryWriter("../logs")
image_path = "../images/b3b3384bd273c53dd53b9bbb9a267934.png"
image = Image.open(image_path)
#totensor
totensor_trans = transforms.ToTensor()
image_trans = totensor_trans(image)
writer.add_image("totensor",image_trans,1)

#normalize
print(image_trans[0][0][0])
normal_trans = transforms.Normalize([1,3,5], [3,2,1])
image_transnorm = normal_trans(image_trans)
print(image_transnorm[0][0][0])
writer.add_image("normal",image_transnorm,2)

#resize
print(image.size)
trans_resize = transforms.Resize((512,512))
img_resize = trans_resize(image)
print(img_resize.size)
img_resize = totensor_trans(img_resize)
writer.add_image("resize",img_resize,1)

#compose,相当于组合转换，一次性能进行多个转换
trans_compose = transforms.Compose([trans_resize,totensor_trans])#这里变换有先后顺序，前面的需要image类型
image_compose = trans_compose(image)
writer.add_image("compose",image_compose,1)

#randomCrop
trans_crop = transforms.RandomCrop(512)
trans_randomcrop = transforms.Compose([trans_crop,totensor_trans])
for i in range(10):
    image_randomcrop = trans_randomcrop(image)
    writer.add_image("randomcrop",image_randomcrop,i)
writer.close()