from PIL import Image
from torch.utils.tensorboard import SummaryWriter
writer = SummaryWriter("../logs")
image_path = "../dataset/train/ants/0013035.jpg"
image = Image.open(image_path)
writer.add_image(image)
writer.close()