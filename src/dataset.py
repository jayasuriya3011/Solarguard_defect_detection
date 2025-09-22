import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as T

class SolarDataset(Dataset):
    def __init__(self, df, img_size=128, mode='train'):
        self.df = df.reset_index(drop=True)
        self.img_size = img_size
        self.mode = mode
        self.transform = self.build_transforms()

    def build_transforms(self):
        if self.mode=='train':
            return T.Compose([
                T.Resize((self.img_size,self.img_size)),
                T.RandomHorizontalFlip(),
                T.RandomVerticalFlip(),
                T.ColorJitter(0.2,0.2,0.2,0.1),
                T.ToTensor(),
                T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
            ])
        else:
            return T.Compose([
                T.Resize((self.img_size,self.img_size)),
                T.ToTensor(),
                T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
            ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row.image).convert('RGB')
        img = self.transform(img)
        label = row.label_idx if 'label_idx' in self.df.columns else row.label
        return img, label
