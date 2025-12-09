""" 

"""

from pathlib import Path
import numpy as np
import pandas as pd
from typing import Union, List
from collections import defaultdict
import nibabel as nib
from tqdm import tqdm

from CP.CP_utils import get_conf_scores_from_files
from totalsegmentator.resampling import change_spacing

top_to_bottom_order = [0, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16, 15,
                       14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1]

resample = 1.5

def merge_score_dicts(dicts):
    merged = defaultdict(list)
    for d in dicts:
        for k, v in d.items():
            merged[k].extend(v)
    return dict(merged)

# for each fold, get the q_hats
def get_conf_scores_from_files_and_patients(tmp_folders: Union[List[str], str], patients: List[str]):
    """ 
    Get conformity scores from temporary files generated during conformal prediction.
    Args:
        tmp_folders (Union[List[str], str]): List of paths to temporary folders or a single path.
    Returns:
        dict: A dictionary containing conformity scores for each label.
    """
    all_conformity_scores = defaultdict(list)
    for i, tmp_file in enumerate(tmp_folders):
        tmp_files = Path(tmp_file).glob("*.npz")
        for j, tmp_file in enumerate(tmp_files):
            data_batch = np.load(tmp_file, allow_pickle=True)
            for case in data_batch.files:
                if case not in patients:
                    continue
                conformity_dict = dict(data_batch[case].item())
                for key, value in conformity_dict.items():
                    if key in all_conformity_scores:
                        all_conformity_scores[key].extend(value)
                    else:
                        all_conformity_scores[key] = value

    return all_conformity_scores

# 1. Load the conformity scores:
conf_scores_cal = Path("/data/blanca/tmp/smaller_train_set/data_calibration_50_patients")
all_conformity_scores = get_conf_scores_from_files([conf_scores_cal])

# 2. define a set of significance levels to search in
alphas = np.linspace(0.01, 0.1, 10)

# 3. Get all the patients used in the calibration and create 5 folds of 10 patients each
data_calibration = pd.read_csv("/home/blanca/spine_project/SpineSeg_QC/data/CP_calibration/data_calibration_50_patients.csv")
patients = data_calibration["case"].unique()
np.random.seed(42)
np.random.shuffle(patients)
patients_folds = np.array_split(patients, 5)

# get the conformity scores for each fold
conf_scores_fold1 = get_conf_scores_from_files_and_patients([conf_scores_cal], patients_folds[0])
conf_scores_fold2 = get_conf_scores_from_files_and_patients([conf_scores_cal], patients_folds[1])
conf_scores_fold3 = get_conf_scores_from_files_and_patients([conf_scores_cal], patients_folds[2])
conf_scores_fold4 = get_conf_scores_from_files_and_patients([conf_scores_cal], patients_folds[3])
conf_scores_fold5 = get_conf_scores_from_files_and_patients([conf_scores_cal], patients_folds[4])

conf_scores_cal_folds = {
    1: {"validation_patients": patients_folds[0], "calibration": merge_score_dicts([conf_scores_fold2, conf_scores_fold3, conf_scores_fold4, conf_scores_fold5])},
    2: {"validation_patients": patients_folds[1], "calibration": merge_score_dicts([conf_scores_fold1, conf_scores_fold3, conf_scores_fold4, conf_scores_fold5])},
    3: {"validation_patients": patients_folds[2], "calibration": merge_score_dicts([conf_scores_fold1, conf_scores_fold2, conf_scores_fold4, conf_scores_fold5])},
    4: {"validation_patients": patients_folds[3], "calibration": merge_score_dicts([conf_scores_fold1, conf_scores_fold2, conf_scores_fold3, conf_scores_fold5])},
    5: {"validation_patients": patients_folds[4], "calibration": merge_score_dicts([conf_scores_fold1, conf_scores_fold2, conf_scores_fold3, conf_scores_fold4])}   
}

results = pd.DataFrame()
results_rows = []

# 4. OUTER LOOP - Iterate over the alphas
for alpha in alphas:
    print(f"Processing alpha: {alpha:.2f}")
    
    # 5. INNER LOOP - Iterate over the folds
    for fold_idx in range(1, 6):
        print(f"Processing fold {fold_idx}")
        
        # Get the validation and calibration scores for the current fold
        validation_patients = conf_scores_cal_folds[fold_idx]["validation_patients"]
        calibration_scores = conf_scores_cal_folds[fold_idx]["calibration"]
        
        # 6. Calculate the q_hat for each label
        q_hats = {}
        for label, scores in calibration_scores.items():
            q_hat = np.quantile(calibration_scores[label], 1 - alpha)
            q_hats[label] = q_hat

        # loop over the validation patients and collect the per voxel correctness and uncertainty
        for patient in tqdm(validation_patients, desc=f"Processing fold {fold_idx} patients", total=len(validation_patients)):
            gt_mask_path = Path(data_calibration[data_calibration["case"] == patient]["gt_path"].values[0])
            pred_probs_dir = Path(data_calibration[data_calibration["case"] == patient]["seg_path"].values[0]).parent / "segmentations"
            if not pred_probs_dir.exists():
                pred_probs_dir = Path(data_calibration[data_calibration["case"] == patient]["seg_path"].values[0]).parent
            try:
                pred_probs_path = list(pred_probs_dir.glob("*.npz"))[0]
                pred_affine_path = list(pred_probs_dir.glob("*.pkl"))[0]
            except IndexError:
                print(f"Prediction probabilities or affine file not found for patient {pred_probs_dir}")
                continue

            gt_mask = nib.load(gt_mask_path)
            pred_probs = np.load(pred_probs_path)["probabilities"]
            pred_probs = pred_probs[top_to_bottom_order]
            pred_probs = np.transpose(pred_probs, (3,2,1,0))

            # resample the ground truth mask
            gt_rsp = change_spacing(gt_mask, resample, order=0, dtype=np.uint8)
            gt_data = gt_rsp.get_fdata().astype(np.uint8)
            labels = set(gt_data.flatten()) - {0}

            pred_mask = np.argmax(pred_probs, axis=-1)
            assert pred_mask.shape == gt_data.shape, f"Prediction mask shape {pred_mask.shape} does not match ground truth shape {gt_data.shape}"
            H, W, D, C = pred_probs.shape
            # Apply per-label thresholds
            prob_thresholds = np.ones(C, dtype=np.float64)
            for label, q in q_hats.items():
                label = int(label)
                prob_thresholds[label] = 1.0 - q
            set_valued_mask = pred_probs >= prob_thresholds  # shape (H, W, D, C)
            uncertainty = np.sum(set_valued_mask, axis=-1)  # shape (H, W, D)
            uncertain_mask = uncertainty > 1
            certain_mask = uncertainty <= 1

            for label in labels:
                if str(label) not in q_hats:
                    continue
                # Get the mask for the current label
                gt_label_mask = (gt_data == label)
                pred_label_mask = (pred_mask == label)

                # get a binary mask of incorrect predictions
                incorrect_mask = np.logical_and(gt_label_mask, np.logical_not(pred_label_mask))
                # get a binary mask of uncertain predictions (voxels in set-valued mask that have more than one label and one of them is the current label)
                uncertain_label_mask = np.logical_and(uncertain_mask, set_valued_mask[..., label])

                # get a binary mask of correct predictions
                correct_mask = np.logical_and(gt_label_mask, pred_label_mask)
                # get a binary mask of certain predictions
                certain_label_mask = np.logical_and(certain_mask, set_valued_mask[..., label])

                # compute the agreement between incorrect and uncertain predictions
                agreement_uncertain = np.sum(np.logical_and(incorrect_mask, uncertain_label_mask)) / np.sum(uncertain_label_mask) if np.sum(uncertain_label_mask) > 0 else 0.0
                # compute the agreement between correct and certain predictions
                agreement_certain = np.sum(np.logical_and(correct_mask, certain_label_mask)) / np.sum(certain_label_mask) if np.sum(certain_label_mask) > 0 else 0

                new_row = {
                    "case": patient,
                    "label": label,
                    "alpha": alpha,
                    "fold": fold_idx,
                    "q_hat": q_hats[str(label)],
                    "agreement_uncertain": agreement_uncertain,
                    "agreement_certain": agreement_certain
                }
                results_rows.append(new_row)

    # Save the results
    results = pd.DataFrame(results_rows)
    results_path = Path("/data/blanca/tmp/smaller_train_set/data_calibration_50_patients/results_calibration_50_patients.csv")
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(results_path, index=False)