# SpineSeg Quality Control

Spine Segmentation Quality Control in the form of a Unet + classifier head that takes in a CT scan and its corresponding per-vertebra labels and outputs a class 0 or 1 for predicted correct/incorrect segmentation.

## How to train
```python train.py config/train.yaml```