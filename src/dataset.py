import os
import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

class data(Dataset):
    def __init__(self, dataset_name, dataset_path, transform_fn=None):
        if dataset_name in ['TissueMNIST', 'PathMNIST', 'TMED2']:
            pass

        elif dataset_name == 'AIROGS':
            df = pd.read_csv(dataset_path)

            image_paths = []
            labels = []

            for _, row in df.iterrows():
                image_id = str(row['challenge_id'])
                label = int(row['class_num'])

                found = False
                for subfolder in map(str, range(6)):
                    image_path = os.path.join("/home/yspark/project/data", subfolder, image_id + ".jpg")
                    if os.path.exists(image_path):
                        image_paths.append(image_path)
                        labels.append(label)
                        found = True
                        break

                if not found:
                    print(f"?? Warning: {image_id}.jpg not found in any subfolder.")

            self.paths = image_paths
            self.labels = labels

        else:
            raise NameError('Check')

        self.force_resize = transforms.Resize((224, 224))  # ? 항상 resize 적용

        if transform_fn is None:
            self.transform_fn = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5]*3, std=[0.5]*3)
            ])
        else:
            self.transform_fn = transform_fn

    def __getitem__(self, idx):
        image = Image.open(self.paths[idx]).convert('RGB')
        label = self.labels[idx]

        image = self.force_resize(image)  # ? 항상 resize 실행

        if self.transform_fn:
            image = self.transform_fn(image)

        return image, label

    def __len__(self):
        return len(self.labels)
