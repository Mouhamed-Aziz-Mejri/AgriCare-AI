"""Day 3: dataset + preprocessing. Augmentation ONLY on the training split."""
import json
from pathlib import Path

import pandas as pd
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]  # ImageNet stats (needed for ResNet)


def get_transforms(img_size: int, train: bool):
    if train:
        return T.Compose([
            T.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
            T.RandomHorizontalFlip(),
            T.RandomRotation(15),
            T.ColorJitter(brightness=0.2, contrast=0.2),
            T.ToTensor(),
            T.Normalize(MEAN, STD),
        ])
    return T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])


class LeafDataset(Dataset):
    def __init__(self, csv_path, raw_dir, class_names, transform):
        self.df = pd.read_csv(csv_path)
        self.raw_dir = Path(raw_dir)
        self.class_to_idx = {c: i for i, c in enumerate(class_names)}
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(self.raw_dir / row["path"]).convert("RGB")
        return self.transform(img), self.class_to_idx[row["label"]]


def load_class_names(splits_dir):
    with open(Path(splits_dir) / "classes.json") as f:
        return json.load(f)


def make_loader(params, split: str, shuffle: bool = None):
    d, t = params["data"], params["train"]
    classes = load_class_names(d["splits_dir"])
    train = split == "train"
    ds = LeafDataset(Path(d["splits_dir"]) / f"{split}.csv", d["raw_dir"], classes,
                     get_transforms(d["img_size"], train))
    return DataLoader(ds, batch_size=t["batch_size"], shuffle=train if shuffle is None else shuffle,
                      num_workers=t["num_workers"], pin_memory=True)
