from torch.utils.tensorboard import SummaryWriter
import numpy as np
from PIL import Image
writer = SummaryWriter("../logs")
image_path = "../dataset/train/bees/16838648_415acd9e3f.jpg"
image_PIL = Image.open(image_path)
image = np.array(image_PIL)
writer.add_image("test",image,2,dataformats="HWC")
for i in range(100):
    writer.add_scalar("y=2x",2*i,i)
writer.close()