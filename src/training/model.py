import torch
from typing import Dict, Tuple, List, Union
import logging
from rich.logging import RichHandler
import numpy as np

from anatomix.model.network import Unet

logger = logging.getLogger(__name__)

class AnatomixClassifier(torch.nn.Module):
    def __init__(self, input_nc: int, unet_weights: str, pretrained_weights: str, n_classes: int = 1, device: str = "cuda:0"):
        """
        Initialize the AnatomixClassifier with the given parameters.
        
        Args:
            input_nc (int): Number of input channels.
            unet_weights (str): Path to the pre-trained U-Net weights.
            n_classes (int): Number of output classes. Default is 2.
        """
        super(AnatomixClassifier, self).__init__()
        self.input_nc = input_nc
        self.unet_weights = unet_weights
        self.pretrained_weights = pretrained_weights
        self.n_classes = n_classes
        self.device = device

        # Build the encoder
        self.encoder = self.build_encoder({
            "unet_weigts": unet_weights,
            "pretrained_weights": pretrained_weights,
            "input_nc": input_nc,
        }).to(device)
        self.FCL = self.build_classifier_head(steps=(256, 128, 32)).to(device)

        if pretrained_weights is not None:
            logger.info(f"Loading weights from the checkpoint {pretrained_weights}")
            self.load_state_dict(
                torch.load(pretrained_weights),
                strict=True,
            )

    def __call__(self, input_tensor: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the model.
        
        Args:
            input_tensor (torch.Tensor): The input tensor.
        
        Returns:
            torch.Tensor: The output tensor.
        """
        return self.predict(input_tensor)

    def build_encoder(self, encoder_config: Dict) -> Unet:
        """
        Build the encoder based on the provided configuration.
        """
        # first build the basic encoder
        model = Unet(
            dimension=3,  # Only 3D supported for now
            input_nc=1,  # number of input channels
            output_nc=16,  # number of output channels
            num_downs=4,  # number of downsampling layers
            ngf=16,  # channel multiplier
        ).cuda()

        unet_weights = encoder_config.get("unet_weights")
        pretrained_weights = encoder_config.get("pretrained_weights")
        if pretrained_weights is None and unet_weights is not None:
            logger.info(f"Loading weights from anatomix {unet_weights}")
            model.load_state_dict(
                torch.load(unet_weights),
                strict=True,
            )
        
        # modify the number of input channels
        input_nc = encoder_config.get("input_nc", 1)
        if input_nc != 1:
            logger.info(f"Changing input channels from 1 to {input_nc}")
            model.model[0] = torch.nn.Conv3d(
                in_channels=input_nc,
                out_channels=16,
                kernel_size=(3, 3, 3),
                stride=(1, 1, 1),
                padding="same",
                bias=False,
                padding_mode="reflect",
            )

        if pretrained_weights is None and unet_weights is not None:
            # initialize the weights of the first layer
            torch.nn.init.kaiming_normal_(model.model[0].weight, mode="fan_out", nonlinearity="relu")

        return torch.nn.Sequential(*list(model.model[:37]))
    
    def build_classifier_head(self, steps: Union[Tuple, List] = (256, 128, 32)) -> torch.nn.Sequential:
        """
        Build the classifier head.
        
        Args:
            n_steps (int): Number of steps in the classifier head.
        
        Returns:
            torch.nn.Sequential: The classifier head.
        """
        layers = []
        layers.append(torch.nn.AdaptiveAvgPool3d((1, 1, 1)))
        layers.append(torch.nn.Flatten())
        for i in range(len(list(steps)) - 1):
            layers.append(torch.nn.Linear(steps[i], steps[i+1]))
            # layers.append(torch.nn.BatchNorm1d(steps[i+1]))
            # layers.append(torch.nn.Dropout(0.3))
            layers.append(torch.nn.ReLU())
        layers.append(torch.nn.Linear(steps[-1], self.n_classes))
        return torch.nn.Sequential(*layers)
            
    def predict(self, input_tensor: torch.Tensor) -> torch.Tensor:
        """
        Predict the class of the input tensor.
        """
        # Ensure the input tensor is on the same device as the model
        input_tensor = input_tensor.to(self.device)
        
        # Forward pass through the encoder
        features = self.encoder(input_tensor)
        
        # Apply a fully connected layer to get the final class predictions
        predictions = self.FCL(features)
        return predictions
    
    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the model.
        
        Args:
            input_tensor (torch.Tensor): The input tensor.
        
        Returns:
            torch.Tensor: The output tensor.
        """
        return self.predict(input_tensor)
        