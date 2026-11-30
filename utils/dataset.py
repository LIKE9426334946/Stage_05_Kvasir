from pathlib import Path

import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2, InterpolationMode


class KvasirDataset(Dataset):
    def __init__(self, root, images, masks, image_size):
        super().__init__()

        self.image_dir = Path(root) / images
        self.mask_dir = Path(root) / masks

        self.image_paths = sorted(self.image_dir.glob("*.jpg"))

        self.image_transform = v2.Compose(
            [
                v2.ToImage(),
                v2.Resize(image_size),
                v2.ToDtype(torch.float32, scale=True),
            ]
        )
        self.mask_transform = v2.Compose(
            [
                v2.ToImage(),
                v2.Resize(image_size, interpolation=InterpolationMode.NEAREST),
                v2.ToDtype(torch.float32, scale=True),
            ]
        )

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        image_path = self.image_paths[index]

        # mask文件名和图片是一一对应的
        mask_path = self.mask_dir / image_path.name

        image = self.image_transform(image)
        mask = self.mask_transform(mask)
        mask = (mask >= 0.5).float()
        return image, mask


if __name__ == "__main__":
    from config import load_config

    config = load_config()
    data_config = config["dataset"]
    KvasirDataset(data_config["root"], data_config["images"], data_config["masks"], data_config["image_size"])
    print("jieshu")
