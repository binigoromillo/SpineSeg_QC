
import nibabel as nib
import numpy as np
from pathlib import Path
import logging
from rich.logging import RichHandler
import pandas as pd
from tqdm import tqdm

logging.basicConfig(
    level=logging.DEBUG,
    format="%(message)s",
    datefmt="[%X]",
    handlers=[RichHandler()]
)

logger = logging.getLogger("compare_segmentations")

vertebrae_label_mapping = {
    1: 50, #vertebrae_C1
    2: 49, #vertebrae_C2
    3: 48, #vertebrae_C3
    4: 47, #vertebrae_C4
    5: 46, #vertebrae_C5
    6: 45, #vertebrae_C6
    7: 44, #vertebrae_C7
    8: 43, #vertebrae_T1
    9: 42, #vertebrae_T2
    10: 41, #vertebrae_T3
    11: 40, #vertebrae_T4
    12: 39, #vertebrae_T5
    13: 38, #vertebrae_T6
    14: 37, #vertebrae_T7
    15: 36, #vertebrae_T8
    16: 35, #vertebrae_T9
    17: 34, #vertebrae_T10
    18: 33, #vertebrae_T11
    19: 32, #vertebrae_T12
    20: 31, #vertebrae_L1
    21: 30, #vertebrae_L2
    22: 29, #vertebrae_L3
    23: 28, #vertebrae_L4
    24: 27, #vertebrae_L5
}

vertebrae_labels = {
    1: "vertebrae_C1",
    2: "vertebrae_C2",
    3: "vertebrae_C3",
    4: "vertebrae_C4",
    5: "vertebrae_C5",
    6: "vertebrae_C6",
    7: "vertebrae_C7",
    8: "vertebrae_T1",
    9: "vertebrae_T2",
    10: "vertebrae_T3",
    11: "vertebrae_T4",
    12: "vertebrae_T5",
    13: "vertebrae_T6",
    14: "vertebrae_T7",
    15: "vertebrae_T8",
    16: "vertebrae_T9",
    17: "vertebrae_T10",
    18: "vertebrae_T11",
    19: "vertebrae_T12",
    20: "vertebrae_L1",
    21: "vertebrae_L2",
    22: "vertebrae_L3",
    23: "vertebrae_L4",
    24: "vertebrae_L5",
}


gt_labels_dir = Path("/nfs/centipede/Blanca/datasets/verse/processed")
TS_segmentations_dir = Path("/data/blanca/datasets/VerSe/TotalSegmentator_probs")
save_dir = Path("/home/blanca/spine_project/SpineSeg_QC/data")
logs_dir = Path("/home/blanca/spine_project/SpineSeg_QC/logs")
save_dir.mkdir(parents=True, exist_ok=True)
logs_dir.mkdir(parents=True, exist_ok=True)

datasets = ["verse20"]# , "COVID-19", "HNSCC-3DCT-RT_neck", "Liver", "Verse"]

for dataset in datasets:
    datframe_path = save_dir / f"segmentation_metrics_{dataset}.csv"
    if datframe_path.exists():
        logger.info(f"Loading existing dataframe from {datframe_path}")
        seg_metrics = pd.read_csv(datframe_path)
        logger.info(f"Loaded {len(seg_metrics)} rows")
    else:
        logger.info(f"Creating new dataframe")
        seg_metrics = pd.DataFrame(columns=["seg_path", "gt_path", "dataset", "case", "vertebra", "dice", "iou", "resolution"])
        
    logger.info(f"Processing dataset {dataset}")
    dataset_dir = gt_labels_dir / dataset / "derivatives"
    # check if the files are folders or nifti files
    labels = list(dataset_dir.glob("*.nii.gz"))
    if not labels:
        cases = [f for f in dataset_dir.glob("*") if f.is_dir()]
        if not cases:
            continue
        case_names = [case.name for case in cases]
        # check if there is a segmentation folder for each case
        if (cases[0] / "segmentations").exists():
            labels = [case / "segmentations" / "spine.seg.nii.gz" for case in cases]
        else:
            labels = [case / list(case.glob("*.nii.gz"))[0] for case in cases if list(case.glob("*.nii.gz"))]
    if not labels:
        logger.error(f"No cases found in {dataset_dir}. Please check the path.")
        continue
    for label, case_name in tqdm(zip(labels, case_names), desc=f"Processing {dataset}", total=len(labels)):
        try:
            # check if the label has already been processed
            if seg_metrics[seg_metrics["gt_path"] == str(label)].shape[0] > 0:
                logger.info(f"Label {label} already processed")
                continue
            logger.info(f"Processing label {label}")
            TS_seg_path = TS_segmentations_dir / dataset / case_name / f"{case_name}.nii.gz"
            if not TS_seg_path.exists():
                print(f"File {TS_seg_path} does not exist")
                continue
            # load the gt label and the total segmentator segmentation
            logger.debug(f"Loading {label} and {TS_seg_path}")
            gt_label = nib.load(label, mmap=True)
            resolution = gt_label.header.get_zooms()[:3]  # Get the resolution from the header
            TS_seg = nib.load(TS_seg_path, mmap=True)
            logger.debug(f"Loaded {label} and {TS_seg_path}")
            gt_label = np.asanyarray(gt_label.dataobj)
            TS_seg = np.asanyarray(TS_seg.dataobj)
            logger.debug(f"Got data from {label} and {TS_seg_path}")
            # check if the shapes are the same
            assert gt_label.shape == TS_seg.shape, f"Shapes are different: {gt_label.shape} != {TS_seg.shape}"
            # filter out the segmentations outside the spine for the total segmentator volume
            spine_seg = np.zeros_like(TS_seg)
            logger.debug(f"Filtering out the segmentations outside the spine")
            max_label = int(TS_seg.max())
            lut = np.zeros(max_label + 1, dtype=np.uint8)
            for new_lb, ts_lb in vertebrae_label_mapping.items():
                if ts_lb <= max_label:
                    logger.debug(f"Mapping {new_lb} to {ts_lb}")
                    lut[ts_lb] = new_lb
                else:
                    logger.debug(f"Skipping mapping {new_lb} → {ts_lb} (not present in this scan)")
            spine_seg = lut[TS_seg.astype(int)]
            logger.debug(f"Filtered out the segmentations outside the spine")
            # assert np.unique(spine_seg).shape[0] == np.unique(gt_label).shape[0], f"Number of unique labels are different: {np.unique(spine_seg).shape[0]} != {np.unique(gt_label).shape[0]}"
            # save the new segmentation
            logger.debug(f"Saving the new segmentation")
            spine_seg_path = TS_segmentations_dir / dataset / label.name.replace("_seg", "_spine")
            nib.save(nib.Nifti1Image(spine_seg, nib.load(label).affine), spine_seg_path)
            logger.info(f"Saved spine segmentation to {spine_seg_path}")
            # Precompute unique labels
            gt_unique = np.unique(gt_label)
            spine_unique = np.unique(spine_seg)
            results = []
            for vert_lb, vertebra_type in vertebrae_labels.items():
                if vert_lb not in gt_unique or vert_lb not in spine_unique:
                    logger.warning(f"Label {vert_lb} not found in spine segmentation or gt label")
                    continue
                gt_mask = (gt_label == vert_lb)
                pred_mask = (spine_seg == vert_lb)
                intersection = np.count_nonzero(gt_mask & pred_mask)
                gt_sum = np.count_nonzero(gt_mask)
                pred_sum = np.count_nonzero(pred_mask)
                union = gt_sum + pred_sum - intersection
                if gt_sum + pred_sum == 0:
                    dice = 0.0
                else:
                    dice = 2 * intersection / (gt_sum + pred_sum)
                iou = intersection / union if union > 0 else 0.0
                results.append({
                    "seg_path": str(spine_seg_path),
                    "gt_path": str(label),
                    "dataset": dataset,
                    "case": label.stem,
                    "vertebra": vertebra_type,
                    "dice": dice,
                    "iou": iou,
                    "resolution": resolution
                })
            # Append all results at once (much faster)
            seg_metrics = pd.concat([seg_metrics, pd.DataFrame(results)], ignore_index=True)
            # Save only once per label
            seg_metrics.to_csv(save_dir / f"segmentation_metrics_{dataset}.csv", index=False)
        except Exception as e:
            logger.error(f"Error processing {label}: {e}")
            # Log the error to a file
            with open(logs_dir / "segmentation_errors.log", "a") as f:
                f.write(f"Error processing {label}: {e}\n")
            continue

logger.info("Segmentation metrics saved to segmentation_metrics.csv")

            

