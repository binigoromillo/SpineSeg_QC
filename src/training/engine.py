import torch 
import logging
from rich.logging import RichHandler
import neptune
import math
from tqdm import tqdm
from torch.cuda.amp import GradScaler, autocast
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)

run = neptune.init_run(
    project="binigoromillo/SpineSeg-QC",
    api_token="eyJhcGlfYWRkcmVzcyI6Imh0dHBzOi8vYXBwLm5lcHR1bmUuYWkiLCJhcGlfdXJsIjoiaHR0cHM6Ly9hcHAubmVwdHVuZS5haSIsImFwaV9rZXkiOiI2ZjUxYjE4MC1lZTI0LTQ4ZTAtOTc4OC1kZTcyNjQ5ZGNkNTgifQ==",
)

class WarmUpCosineScheduler:
    def __init__(self, base_lr, n_epochs, warmup_pct, init_factor=1e-3):
        self.base_lr = base_lr
        self.n_epochs = n_epochs
        self.warmup_epochs = int(n_epochs * warmup_pct)
        self.init_factor = init_factor  # e.g., 1e-3

    def __call__(self, current_epoch):
        if current_epoch < self.warmup_epochs:
            alpha = current_epoch / max(1, self.warmup_epochs)
            return self.init_factor + (1.0 - self.init_factor) * alpha
        else:
            cosine_progress = (current_epoch - self.warmup_epochs) / max(1, self.n_epochs - self.warmup_epochs)
            return 0.5 * (1.0 + math.cos(math.pi * cosine_progress))

class Trainer:
    def __init__(self, model, optimizer, criterion, scheduler, device, grad_accumulation_steps=1, save_dir: str = "checkpoints"):
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.scheduler = scheduler
        self.device = device
        self.grad_accumulation_steps = grad_accumulation_steps
        self.save_dir = save_dir

        if not Path(self.save_dir).exists():
            Path(self.save_dir).mkdir(parents=True, exist_ok=True)

    def train(self, train_loader, val_loader, num_epochs):
        run["train/lr"].log(self.optimizer.param_groups[0]["lr"])
        scaler = GradScaler()
        for epoch in tqdm(range(num_epochs), desc="Training", total=num_epochs):
            self.model.train()
            running_loss = 0.0
            best_val_loss = float("inf")

            logits_distribution = []

            for step, batch in enumerate(train_loader):
                inputs, labels, scan_paths = batch
                inputs, labels = inputs.to(self.device), labels.to(self.device)

                # # Zero the parameter gradients
                # self.optimizer.zero_grad()

                with autocast():
                    # Forward pass
                    logits = self.model(inputs)
                    loss = self.criterion(logits, labels)

                    preds = torch.sigmoid(logits)

                # Collect logits distribution
                if (epoch + 1) % 10 == 0:
                    logits_distribution.extend(logits.detach().cpu().flatten().numpy())

                # Backward pass and optimize
                scaler.scale(loss).backward()

                if (step + 1) % self.grad_accumulation_steps == 0 or step == len(train_loader) - 1:
                    scaler.step(self.optimizer)
                    scaler.update()
                    self.optimizer.zero_grad()

                running_loss += loss.item()

            run["train/loss"].log(running_loss / len(train_loader))
            logger.info(f"Epoch [{epoch+1}/{num_epochs}], Loss: {running_loss/len(train_loader)}")

            # Step the scheduler
            self.scheduler.step()
            run["train/lr"].log(self.optimizer.param_groups[0]["lr"])

            # Validation every 10 epochs
            if (epoch + 1) % 10 == 0:
                logger.info(f"Validating at epoch {epoch+1}")
                val_loss = self.validate(val_loader)

                # remove the model with name format model_epoch_{int}.pth
                for model in Path(self.save_dir).glob("model_epoch_*.pth"):
                    if int(model.stem.split("_")[-1]) < epoch + 1:
                        model.unlink()
                torch.save(self.model.state_dict(), f"{self.save_dir}/model_epoch_{epoch+1}.pth")
                logger.info(f"Model saved at epoch {epoch+1}")

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    # save the model
                    torch.save(self.model.state_dict(), f"{self.save_dir}/model_best.pth")
                    logger.info(f"Best model saved at epoch {epoch+1}")
                
                # plot the logits distribution
                plt.figure(figsize=(6, 4))
                plt.hist(logits_distribution, bins=50, alpha=0.5, color='skyblue', edgecolor="black", label='Logits Distribution')
                plt.title(f"Logits Distribution at Epoch {epoch+1}")
                plt.xlabel("Logits")
                plt.ylabel("Frequency")
                plt.grid()
                plt.tight_layout()
                plt.savefig(f"{self.save_dir}/logits_distribution.png")
                plt.close()

        run.stop()
        logger.info("Training complete.")

    def validate(self, val_loader):
        self.model.eval()
        with torch.no_grad():
            val_loss = 0.0
            for batch in val_loader:
                inputs, labels, scan_paths = batch
                inputs, labels = inputs.to(self.device), labels.to(self.device)

                logits = self.model(inputs)
                loss = self.criterion(logits, labels)
                val_loss += loss.item()
            
            run["validation/loss"].log(val_loss / len(val_loader))
            logger.info(f"Validation Loss: {val_loss/len(val_loader)}")

        return val_loss / len(val_loader)
    
    def test(self, test_loader):
        self.model.eval()
        test_results = pd.DataFrame(columns=["image", "label", "predictions"])
        with torch.no_grad():
            test_loss = 0.0
            for batch in test_loader:
                inputs, labels, scan_paths = batch
                inputs, labels = inputs.to(self.device), labels.to(self.device)

                logits = self.model(inputs)
                loss = self.criterion(logits, labels)
                test_loss += loss.item()

                outputs = torch.sigmoid(logits)

                # Save the predictions
                for i in range(len(inputs)):
                    new_row = pd.DataFrame({
                        "image": [scan_paths[i]],
                        "label": [labels[i].cpu().numpy()],
                        "predictions": [outputs[i].cpu().numpy()],
                    })
                    test_results = pd.concat([test_results, new_row], ignore_index=True)
            test_results.to_csv(self.save_dir + "/test_results.csv", index=False)
            
            logger.info(f"Test Loss: {test_loss/len(test_loader)}")
