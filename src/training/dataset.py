""" 
Create a dataset class for the model that loads CT scans and its masks
"""

from pathlib import Path
import numpy as np
import logging
from torch.utils.data import Dataset
from rich.logging import RichHandler
import pandas as pd
import torch
from training.transforms import pad_tensor

logger = logging.getLogger(__name__)

class SpineDataset(Dataset):
    """
    Dataset class for the Spine1K dataset.
    Loads CT scans and their corresponding masks.
    """
    def __init__(self, data: pd.DataFrame, stats: dict = None, transforms: callable = None, num_classes: int = 25, input_size: int = 192):
        self.data = data
        self.scan_paths = data["scan_path"].tolist()
        self.mask_paths = data["mask_path"].tolist()
        self.labels = data["label"].tolist()
        assert len(self.scan_paths) == len(self.mask_paths), "Number of scans and masks must be equal"
        assert len(self.scan_paths) == len(self.labels), "Number of scans and labels must be equal"

        self.num_classes = num_classes

        self.input_size = input_size

        self.transforms = transforms

        self.stats = stats
        if stats is not None:
            self.mean = stats["mean"]
            self.std = stats["std"]
        else:
            self.mean = 0
            self.std = 1
        logger.info(f"Using mean: {self.mean} and std: {self.std} for normalization")

    def __len__(self):
        return len(self.scan_paths)
    
    def __class_count__(self):
        """
        Count the number of classes in the dataset
        """
        class_count = {
            label: 0 for label in range(self.num_classes)
        }
        for c in np.unique(np.array(self.labels)):
            class_count[c] = len(np.where(self.labels == c)[0])
        return class_count
    
    def __getitem__(self, idx):
        scan_path = self.scan_paths[idx]
        mask_path = self.mask_paths[idx]
        label = self.labels[idx]

        scan = np.load(scan_path)
        mask = np.load(mask_path)

        # convert to tensors
        scan = torch.tensor(scan, dtype=torch.float32)
        mask = torch.tensor(mask, dtype=torch.float32)

        # Apply transformations if any
        if self.transforms:
            scan, mask = self.transforms(scan, mask)

        # Normalize the scan
        scan = (scan - self.mean) / self.std
        
        # prepare the mask to be one hot encoded
        mask = mask.unsqueeze(0)
        mask = torch.nn.functional.one_hot(mask.long(), num_classes=self.num_classes).permute(0, 4, 1, 2, 3).squeeze(0)
        # remove the background class
        mask = mask[1:, :, :, :]
        # convert the label to a tensor
        label = torch.tensor([label], dtype=torch.float32)

        scan = scan.unsqueeze(0)# add a channel dimension
        input = torch.cat((scan, mask), dim=0) # concatenate the scan and mask along the channel dimension

        # pad the input to the size self.size
        input = pad_tensor(input, self.input_size)

        return input, label, scan_path
    