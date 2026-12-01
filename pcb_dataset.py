from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import ToTensor


class PCBDataset(Dataset):
    def __init__(self, project_dir: Path, split: str):
        csv_path = project_dir / "data" / "processed" / "pcb2_split.csv"
        records = pd.read_csv(csv_path)
        self.records = records.loc[records["split"] == split].reset_index(drop=True)

        self.project_dir = project_dir
        self.to_tensor = ToTensor()

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records.iloc[index]
        image_path = self.project_dir / row["path"]

        with Image.open(image_path) as image:
            image_tensor = self.to_tensor(image.convert("RGB"))

        target = torch.tensor([row["label"]], dtype=torch.float32)

        return image_tensor, target