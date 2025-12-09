"""
Create numpy arrays for the CT scans and masks so its easier to load them
"""
from pathlib import Path
import numpy as np
import logging
from tqdm import tqdm
from rich.logging import RichHandler    
import nibabel as nib
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[RichHandler()],
)
logger = logging.getLogger(__name__)

def get_segmentation_bounds(mask):
    coords = np.argwhere(mask > 0)
    if coords.size == 0:
        return None
    x_min, y_min, z_min = coords.min(axis=0)
    x_max, y_max, z_max = coords.max(axis=0)
    return (x_min, x_max, y_min, y_max, z_min, z_max)

scans_dir = Path("/nfs/centipede/Blanca/Spine1K_raw/data")
masks_dir = Path("/data/blanca/datasets/spine1k/TotalSegmentator")
save_dir = Path("/data/blanca/datasets/spine1k/dataset_segmentation_QC")
cases_csv = pd.read_csv("/home/blanca/spine_project/SpineSeg_QC/data/patient_level_results.csv")
cases = cases_csv["case"].unique()
cases = [case.replace("_seg.nii", "") for case in cases]
save_dir.mkdir(parents=True, exist_ok=True)
new_masks_dir = save_dir / "segmentations"
new_masks_dir.mkdir(parents=True, exist_ok=True)
new_scans_dir = save_dir / "scans"
new_scans_dir.mkdir(parents=True, exist_ok=True)

datasets = [dataset for dataset in scans_dir.glob("*") if dataset.is_dir()]
for dataset in datasets:
    logger.info(f"Processing {dataset.name}")
    for scan in tqdm(dataset.glob("*.nii.gz"), desc=f"Processing {dataset.name}", total=len(list(dataset.glob("*.nii.gz")))):
        scan_stem = str(scan.name.replace(".nii.gz", ""))
        if scan_stem not in cases:
            logger.info(f"Skipping scan {scan_stem}")
            continue
        segmentation_name = scan.name.replace(".nii.gz", "_spine.nii.gz")
        new_scan_file_path = new_scans_dir / f"{scan_stem + '.npy'}"
        new_segmentation_file_path = new_masks_dir / f"{scan_stem + '_spine.npy'}"
        if new_scan_file_path.exists() and new_segmentation_file_path.exists():
            logger.info(f"Scan {scan_stem} already processed")
            continue
        segmentation_path = masks_dir / dataset.name / f"{segmentation_name}"
        scan_img = nib.load(scan)
        scan_array = np.asanyarray(scan_img.dataobj)
        segmentation = nib.load(segmentation_path)
        segmentation_array = np.asanyarray(segmentation.dataobj)
        # check if the shapes are the same
        assert scan_array.shape == segmentation_array.shape, f"Shapes are different: {scan_array.shape} != {segmentation_array.shape}"
        # get the boundaries of the segmentation
        bounds = get_segmentation_bounds(segmentation_array)
        if bounds is None:
            logger.info(f"Segmentation is empty for {scan_stem}")
            continue
        x1, x2, y1, y2, z1, z2 = bounds
        # add 10 pixels to the boundaries
        x1 = max(0, x1 - 10)
        x2 = min(scan_array.shape[0], x2 + 10)
        y1 = max(0, y1 - 10)
        y2 = min(scan_array.shape[1], y2 + 10)
        z1 = max(0, z1 - 10)
        z2 = min(scan_array.shape[2], z2 + 10)
        # crop the scan and segmentation
        scan_array = scan_array[min(x1,x2):max(x1,x2), min(y1,y2):max(y1,y2), min(z1,z2):max(z1,z2)]
        if any(scan_array.shape[i] == 0 for i in range(3)):
            breakpoint()
        segmentation_array = segmentation_array[x1:x2, y1:y2, z1:z2]
        # save the cropped scan and segmentation as numpy arrays
        np.save(new_scan_file_path, scan_array)
        np.save(new_segmentation_file_path, segmentation_array)
        logger.info(f"Saved {scan_stem}")
