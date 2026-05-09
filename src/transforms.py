from PIL import Image
from torchvision import transforms
import cv2
print(cv2.__version__)
image_path = "../dataset/train/ants/0013035.jpg"
image = Image.open(image_path)
totensor_trans = transforms.ToTensor()
trans_image = totensor_trans(image)
print(trans_image)