from typing import Union, Tuple
import torch.nn.functional as F
import torch

class Resize:
    def __init__(self, size: int = 192, keep_ratio: bool = True):
        self.size = size
        self.keep_ratio = keep_ratio

    def __call__(self, image: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Resize the image and mask to the specified size.
        """
        if self.keep_ratio:
            ratio = self.size / max(image.shape)
            new_size = tuple(int(dim * ratio) for dim in image.shape)
        else:
            new_size = (self.size, self.size, self.size)
        
        image = F.interpolate(
            torch.tensor(image).unsqueeze(0).unsqueeze(0),
            size=new_size,
            mode='trilinear',
            align_corners=False

        ).squeeze(0).squeeze(0)
        mask = F.interpolate(
            torch.tensor(mask).unsqueeze(0).unsqueeze(0),
            size=new_size,
            mode='nearest'
        ).squeeze(0).squeeze(0)

        return image, mask

def pad_tensor(tensor: torch.Tensor, target_size: Union[Tuple[int, int, int], int]) -> torch.Tensor:
    """
    Pad the tensor to the target size. Supports 3D, 4D, and 5D tensors.
    """
    if isinstance(target_size, int):
        target_size = (target_size, target_size, target_size)
    elif len(target_size) != 3:
        raise ValueError("target_size must be a tuple of 3 integers or a single integer.")

    # Determine spatial dimensions
    if len(tensor.shape) == 5:
        d, h, w = tensor.shape[2:]
    elif len(tensor.shape) == 4:
        d, h, w = tensor.shape[1:]
    elif len(tensor.shape) == 3:
        d, h, w = tensor.shape
    else:
        raise ValueError("Tensor must be 3D, 4D or 5D.")

    pd = target_size[0] - d
    ph = target_size[1] - h
    pw = target_size[2] - w

    # Ensure no negative padding (e.g., when input is larger than target)
    pd = max(pd, 0)
    ph = max(ph, 0)
    pw = max(pw, 0)

    # Asymmetric padding
    padding = (
        pw // 2, pw - pw // 2,  # (left, right)
        ph // 2, ph - ph // 2,  # (top, bottom)
        pd // 2, pd - pd // 2   # (front, back)
    )

    padded_tensor = F.pad(tensor, padding, mode='constant', value=0)
    return padded_tensor
        