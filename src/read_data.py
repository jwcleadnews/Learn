from torch.utils.data import Dataset
import os
from PIL import Image
class DataSet(Dataset):
    def __init__(self,root_path,label_path):
        self.root_path = root_path
        self.label_path = label_path
        self.path = os.path.join(self.root_path,self.label_path)
        self.image_path = os.listdir(self.path)
    def __getitem__(self, index):
        image_name = self.image_path[index]
        image_item_path = os.path.join(self.root_path,self.label_path,image_name)
        image = Image.open(image_item_path)
        label = self.label_path
        return image,label
    def __len__(self):
        return len(self.image_path)

root_dir = "../dataset/train"
ants_label_dir = "ants"
bees_label_dir = "bees"
ants_dataset = DataSet(root_dir,ants_label_dir)
bees_dataset = DataSet(root_dir,bees_label_dir)
train_dataset = ants_dataset+bees_dataset

