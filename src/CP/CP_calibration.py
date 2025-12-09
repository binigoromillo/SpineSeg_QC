import nibabel as nib
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import tempfile
import pandas as pd
from collections import defaultdict
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

from totalsegmentator.resampling import change_spacing

channel_labels = {  
    0: "background", 1: "sacrum", 2: "vertebrae_S1", 3: "vertebrae_L5",
    4: "vertebrae_L4", 5: "vertebrae_L3", 6: "vertebrae_L2", 7: "vertebrae_L1",
    8: "vertebrae_T12", 9: "vertebrae_T11", 10: "vertebrae_T10", 11: "vertebrae_T9",
    12: "vertebrae_T8", 13: "vertebrae_T7", 14: "vertebrae_T6", 15: "vertebrae_T5",
    16: "vertebrae_T4", 17: "vertebrae_T3", 18: "vertebrae_T2", 19: "vertebrae_T1",
    20: "vertebrae_C7", 21: "vertebrae_C6", 22: "vertebrae_C5", 23: "vertebrae_C4",
    24: "vertebrae_C3", 25: "vertebrae_C2", 26: "vertebrae_C1"
}
top_to_bottom_order = [0, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16, 15,
                       14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1]

vert_labels = {
    "background": 0, "vertebrae_C1": 1, "vertebrae_C2": 2, "vertebrae_C3": 3,
    "vertebrae_C4": 4, "vertebrae_C5": 5, "vertebrae_C6": 6, "vertebrae_C7": 7,
    "vertebrae_T1": 8, "vertebrae_T2": 9, "vertebrae_T3": 10, "vertebrae_T4": 11,
    "vertebrae_T5": 12, "vertebrae_T6": 13, "vertebrae_T7": 14, "vertebrae_T8": 15,
    "vertebrae_T9": 16, "vertebrae_T10": 17, "vertebrae_T11": 18, "vertebrae_T12": 19,
    "vertebrae_L1": 20, "vertebrae_L2": 21, "vertebrae_L3": 22, "vertebrae_L4": 23,
    "vertebrae_L5": 24, "vertebrae_S1": 25, "sacrum": 26
}

results_per_vert = pd.read_csv("/home/blanca/spine_project/SpineSeg_QC/data/CP_calibration/calibration_data.csv")
patient_cases_incorrect = results_per_vert["case"].unique()

# save the conformity scores in temporary files
tmp_dir = Path("/data/blanca/tmp/conformity_scores")
if tmp_dir.exists():
    tmp_files = list(tmp_dir.glob("*.npz"))
    processed_cases = []
    # read all the files to check all the processed cases
    for tmp_file in tmp_files:
        data = np.load(tmp_file, allow_pickle=True)
        processed_cases.extend(data.files)
    processed_cases = list(set(processed_cases))  # Remove duplicates
else:
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_files = []
    processed_cases = []
conformity_scores_dict = defaultdict(lambda: defaultdict(list))
case_ids = []

BATCH_SIZE = 10
resample = 1.5

for i, case in tqdm(enumerate(patient_cases_incorrect), total=len(patient_cases_incorrect)):
    rows = results_per_vert[results_per_vert["case"] == case]
    vertebrae_present = rows["vertebra"].values
    vert_label_present = [vert_labels[v] for v in vertebrae_present if v in vert_labels]
    if rows.empty:
        continue
    row = rows.iloc[0]
    dataset = row["dataset"]
    case_id = row["case"].replace("_seg.nii", "")

    if case_id in processed_cases:
        logging.info(f"Case {case_id} already processed. Skipping.")
        continue

    logging.info(f"Processing case: {case}")
    gt_path = Path(row["gt_path"])
    pred_dir = Path(row["seg_path"]).parent

    if not gt_path.exists():
        logging.warning(f"Ground truth path {gt_path} does not exist. Skipping case {case_id}.")
        continue

    try:
        pred_probs_path = list(pred_dir.glob("*.npz"))[0]
        pred_probs = np.load(pred_probs_path)["probabilities"]
        pred_probs = pred_probs[top_to_bottom_order]
        pred_probs = np.transpose(pred_probs, (3,2,1,0))

        gt = nib.load(gt_path)
        gt_rsp = change_spacing(gt, resample, order=0, dtype=np.uint8)
        gt_data = gt_rsp.get_fdata()

        if pred_probs.shape[:3] != gt_data.shape:
            continue

        # Align flips
        search_comb = ["x_flip", "y_flip", "xy_flip", "no_flip"]
        pred_labels = np.argmax(pred_probs, axis=-1)
        bin_pred = (pred_labels > 0).astype(np.uint8)
        bin_gt = (gt_data > 0).astype(np.uint8)
        bin_pred = bin_pred[:, :, bin_pred.shape[2] // 2 - 15:bin_pred.shape[2] // 2 + 15]
        bin_gt = bin_gt[:, :, bin_gt.shape[2] // 2 - 15:bin_gt.shape[2] // 2 + 15]

        best_dice, best_comb = -1, "no_flip"
        for comb in search_comb:
            if comb == "x_flip":
                flipped = np.flip(bin_pred, axis=0)
            elif comb == "y_flip":
                flipped = np.flip(bin_pred, axis=1)
            elif comb == "xy_flip":
                flipped = np.flip(np.flip(bin_pred, axis=0), axis=1)
            else:
                flipped = bin_pred
            intersection = np.sum(flipped * bin_gt)
            union = np.sum(flipped) + np.sum(bin_gt)
            dice = 2 * intersection / union if union > 0 else 0.0
            if dice > best_dice:
                best_dice, best_comb = dice, comb
        if best_dice < 0.9:
            logging.warning(f"Skipping case {case_id} due to low dice score: {best_dice}")
            continue

        logging.info(f"Best combination for case {case_id}: {best_comb} with dice {best_dice:.4f}")

        if best_comb == "x_flip":
            pred_probs = np.flip(pred_probs, axis=0)
        elif best_comb == "y_flip":
            pred_probs = np.flip(pred_probs, axis=1)
        elif best_comb == "xy_flip":
            pred_probs = np.flip(np.flip(pred_probs, axis=0), axis=1)

        # Flatten and extract conformity scores per label
        probs_flat = pred_probs.reshape(-1, pred_probs.shape[-1])
        gt_flat = gt_data.astype(np.int32).ravel()
        valid_mask = gt_flat > 0
        probs_flat = probs_flat[valid_mask]
        gt_flat = gt_flat[valid_mask]

        true_probs = probs_flat[np.arange(len(gt_flat)), gt_flat]
        scores = 1.0 - true_probs

        for label, score in zip(gt_flat, scores):
            # if the label is not in vertebrae_present (meaning that is either missing in the gt or the pred), do not add it
            if label not in vert_label_present:
                continue
            conformity_scores_dict[case_id][str(int(label))].append(score)

        if i % BATCH_SIZE == 0 and i > 0:
            batch_path = tmp_dir / f"batch_{len(tmp_files)}.npz"
            np.savez(batch_path, **dict(conformity_scores_dict))
            tmp_files.append(batch_path)
            conformity_scores_dict.clear()

    except Exception as e:
        print(f"Error in {case_id}: {e}")
        continue

# Final batch save
if any(len(v) > 0 for v in conformity_scores_dict.values()):
    batch_path = tmp_dir / f"batch_{len(tmp_files)}.npz"
    np.savez(batch_path, **dict(conformity_scores_dict))
    tmp_files.append(batch_path)

print(f"Saved {len(tmp_files)} batches to {tmp_dir}")