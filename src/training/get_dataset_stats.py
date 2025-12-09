from pathlib import Path
import numpy as np
from tqdm import tqdm
import logging
from rich.logging import RichHandler
import json

logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    datefmt="[%X]",
    handlers=[RichHandler()]
)

logger = logging.getLogger(__name__)

scans_dir = Path("/data/blanca/datasets/spine1k/dataset_segmentation_QC/scans")
save_stats = Path("/home/blanca/spine_project/SpineSeg_QC/logs/stats.json")

means = []
stdvs = []
for scan in tqdm(scans_dir.iterdir(), desc="Calculating means and stdvs", total=len(list(scans_dir.iterdir()))):
    if scan.is_file():
        img = np.load(scan)
        means.append(img.mean())
        stdvs.append(img.std())
means = np.array(means)
stdvs = np.array(stdvs)
logger.info(f"Mean: {means.mean()}, Stdv: {stdvs.mean()}")

# save the means and stdvs to a json file
with open(save_stats, "w") as f:
    json.dump({"mean": means.mean(), "std": stdvs.mean()}, f)
