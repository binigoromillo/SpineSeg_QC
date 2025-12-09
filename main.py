import logging 
import argparse
from rich.logging import RichHandler
import pandas as pd
import json
import torch
from torch.utils.data import DataLoader
import yaml

from src.training.engine import Trainer, WarmUpCosineScheduler
from src.training.dataset import SpineDataset
from src.training.transforms import Resize
from src.training.model import AnatomixClassifier

def main():
    # Set up argument parser
    parser = argparse.ArgumentParser(description="Train a model on the Spine1K dataset")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["train", "test"],
        default="train",
        help="Mode to run the script in: train or test",
    )
    parser.add_argument("config", type=str, help="Path to the config file")
    args = parser.parse_args()

    # Set up logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[RichHandler()],
    )
    logger = logging.getLogger(__name__)

    # Load config
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)
    config = argparse.Namespace(**config)
    logger.info(f"Loaded config: {config}")

    # Load data
    n_classes = config.n_classes
    input_channels = config.input_channels
    train_data = pd.read_csv(config.train_csv)
    val_data = pd.read_csv(config.val_csv)
    test_data = pd.read_csv(config.test_csv)
    save_checkpoint_dir = config.save_checkpoint_dir

    # Load stats
    with open(config.stats, "r") as f:
        stats = json.load(f)

    transforms = Resize(
        size=config.target_size,
    )
    if args.mode == "train":
        # Create datasets and dataloaders
        train_dataset = SpineDataset(train_data, stats=stats, transforms=transforms, num_classes=input_channels, input_size=config.target_size)
        val_dataset = SpineDataset(val_data, stats=stats, transforms=transforms, num_classes=input_channels, input_size=config.target_size)
        logger.info(f"Train dataset size: {len(train_dataset)}")
        logger.info(f"Validation dataset size: {len(val_dataset)}")

        train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True, num_workers=config.num_workers)
        val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False, num_workers=config.num_workers)
        
        # Initialize model, optimizer and loss function
        classifier = AnatomixClassifier(
            input_nc=input_channels,
            n_classes=n_classes,
            unet_weights=config.unet_weights,
            pretrained_weights=config.pretrained_weights,
            device=config.device,
        )

        # create an optimizer with a linear warmup and then a cosine annealing schedule
        epochs = config.num_epochs
        lr = config.lr
        optimizer = torch.optim.Adam(
            classifier.parameters(),
            lr=lr,
            weight_decay=config.weight_decay,
        )
        warmup_pct=config.warmup_percentage
        lr_lambda = WarmUpCosineScheduler(base_lr=lr, n_epochs=epochs, warmup_pct=warmup_pct, init_factor=1e-2)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

        # weight the loss function
        class_count = train_dataset.__class_count__()
        pos_weight = torch.tensor([class_count[0] / class_count[1]], dtype=torch.float32).to(config.device)
        criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        logger.info(f"Using pos_weight: {pos_weight} for BCEWithLogitsLoss")

        # Initialize trainer
        trainer = Trainer(classifier, optimizer, criterion, scheduler, device=config.device, grad_accumulation_steps=config.grad_accumulation_steps, save_dir=save_checkpoint_dir)

        # Train the model
        trainer.train(train_loader, val_loader, num_epochs=epochs)
    elif args.mode == "test":
        # Load the model
        classifier = AnatomixClassifier(
            input_nc=input_channels,
            n_classes=n_classes,
            unet_weights=config.unet_weights,
            pretrained_weights=config.pretrained_weights,
            device=config.device,
        )
        classifier.to(config.device)
        criterion = torch.nn.BCEWithLogitsLoss()

        # Create test dataset and dataloader
        test_dataset = SpineDataset(test_data, stats=stats, transforms=transforms, num_classes=input_channels, input_size=config.target_size)
        test_loader = DataLoader(test_dataset, batch_size=config.batch_size, shuffle=False, num_workers=config.num_workers)

        trainer = Trainer(classifier, optimizer=None, criterion=criterion, scheduler=None, device=config.device, grad_accumulation_steps=1, save_dir=save_checkpoint_dir)

        # Test the model
        trainer.test(test_loader)
    else:   
        logger.error("Invalid mode. Choose either 'train' or 'test'.")
        return

if __name__ == "__main__":
    main()