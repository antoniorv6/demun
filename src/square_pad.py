import torchvision.transforms as T
import torchvision.transforms.functional as F
import numpy as np


class SquarePad:
    """
    Pads given image to a square with using the torchvision library.
    
    Suggested by Sunding Wei at
    https://discuss.pytorch.org/t/how-to-resize-and-pad-in-a-torchvision-transforms-compose/71850/5
    """
    def __init__(self, fill: tuple[int, int, int] | int = 0) -> None:
        self._fill = fill

    def __call__(self, image):
        w, h = image.size
        max_wh = np.max([w, h])
        hp = int((max_wh - w) / 2)
        vp = int((max_wh - h) / 2)
        padding = [hp, vp, hp, vp]
        return F.pad(image, padding, self._fill, 'constant') # type: ignore


class PadAndResizeToSquare:
    def __init__(self, size: tuple[int, int], fill: tuple[int, int, int] | int = 0) -> None:
        self._pipeline = T.Compose([
            SquarePad(fill),
            T.Resize(size)
        ])
    
    def __call__(self, image):
        return self._pipeline(image)
