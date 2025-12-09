import numpy as np
import nibabel as nib
import pickle 
import pandas as pd
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm
import json

from totalsegmentator.resampling import change_spacing

from CP.CP_utils import get_conf_scores_from_files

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

mapping_pred_labels = {
    25:26, #sacrum
    26:25, #vertebrae_S1
    27:24, #vertebrae_L5
    28:23, #vertebrae_L4
    29:22, #vertebrae_L3
    30:21, #vertebrae_L2
    31:20, #vertebrae_L1
    32:19, #vertebrae_T12
    33:18, #vertebrae_T11
    34:17, #vertebrae_T10
    35:16, #vertebrae_T9
    36:15, #vertebrae_T8
    37:14, #vertebrae_T7
    38:13, #vertebrae_T6
    39:12, #vertebrae_T5    
    40:11, #vertebrae_T4
    41:10, #vertebrae_T3
    42:9,  #vertebrae_T2
    43:8,  #vertebrae_T1
    44:7,  #vertebrae_C7
    45:6,  #vertebrae_C6
    46:5,  #vertebrae_C5    
    47:4,  #vertebrae_C4
    48:3,  #vertebrae_C3
    49:2,  #vertebrae_C2
    50:1   #vertebrae_C1
}

vert_names = {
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
    25: "vertebrae_S1",
    26: "sacrum"
}

# dataset_folder = "VerSe" #"VerSe" #spine1k

# Constants
resample = 1.5
alpha = 0.05

results_folder = Path("/nfs/centipede/Blanca/results_CP/VALIDATION_50")
results_folder.mkdir(parents=True, exist_ok=True)

logs_dir = results_folder / "logs"
logs_dir.mkdir(parents=True, exist_ok=True)

results_path = Path("/home/blanca/spine_project/SpineSeg_QC/data/CP_validation/validation_data.csv")
results_per_vert = pd.read_csv(results_path)
# if there is no column uncertainty_ratio, add it and set to 0.0
if "uncertain_vol" not in results_per_vert.columns:
    results_per_vert["uncertain_vol"] = 0.0
if "iou_uncertainty" not in results_per_vert.columns:
    results_per_vert["iou_uncertainty"] = 0.0
patients_to_eval = results_per_vert["case"].unique()

###############################################################################
# read the label_alpha_dict from a json file
# ONLY FOR CROSS VALIDATION FOLDS in LIGHTWEIGHT VERSION
label_alpha_dict_path = Path("/data/blanca/tmp/smaller_train_set/data_calibration_50_patients/label_alpha_dict.json")
if label_alpha_dict_path.exists():
    with open(label_alpha_dict_path, 'r') as f:
        label_alpha_dict = json.load(f)
else:
    label_alpha_dict = None
label_alpha_dict = None
###############################################################################
tmp_folders = [
    "/home/blanca/spine_project/SpineSeg_QC/data/CP_calibration/conformity_scores",
]
all_conformity_scores = get_conf_scores_from_files(tmp_folders)

# Remove unwanted labels
for label in [str(i) for i in range(1, 8)]:
    all_conformity_scores.pop(label, None)

# Get q̂ per label
if label_alpha_dict is None:
    q_hats = {
        int(key): np.quantile(scores, 1 - alpha)
        for key, scores in all_conformity_scores.items()
    }
else:
    q_hats = {
        int(key): np.quantile(scores, 1 - label_alpha_dict[key])
        for key, scores in all_conformity_scores.items()
        if key in label_alpha_dict
    }

conformity_scores_counts = {key: len(value) for key, value in all_conformity_scores.items()}
conformity_scores_counts = pd.DataFrame.from_dict(conformity_scores_counts, orient='index', columns=['count'])
conformity_scores_counts = conformity_scores_counts.sort_values(by='count', ascending=False)
print(conformity_scores_counts)

###############################################################################

for key, q in q_hats.items():
    print(f"Label {key}: Set-valued conformal prediction threshold (q̂): {q:.4f}")

# 2. Process patients
for patient in tqdm(patients_to_eval, total=len(patients_to_eval)):

    if results_per_vert[results_per_vert["case"] == patient].uncertain_vol.sum() > 0 and False:
        print(f"Patient {patient} already processed. Skipping.")
        continue
    
    try:
    
        print(f"Processing patient: {patient}")
        case_id = patient.replace("_seg.nii", "")
        dataset = results_per_vert.loc[results_per_vert["case"] == patient, "dataset"].values[0]
        dataset_folder = "VerSe" if dataset == "verse19" or dataset == "verse20" else "spine1k"
        results_case = results_folder / f"{dataset}/{case_id}"

        if results_case.exists():
            print(f"Results for case {case_id} already exist. Skipping.")
            continue
        
        # Load predicted probabilities and segmentation
        TS_probs_dir = Path(f"/data/blanca/datasets/{dataset_folder}/TotalSegmentator_probs/{dataset}/{case_id}")
        Ts_probs_files = list(TS_probs_dir.glob("*.npz"))

        # If no files, try in subfolder
        if not Ts_probs_files:
            TS_probs_dir = TS_probs_dir / "segmentations"
            Ts_probs_files = list(TS_probs_dir.glob("*.npz"))

        if not Ts_probs_files:
            print(f"No predicted probabilities found for patient {patient}. Skipping.")
            continue

        # Load the first .npz file
        probs = np.load(Ts_probs_files[0])["probabilities"]
        probs = probs[top_to_bottom_order]

        TS_pred_data = TS_probs_dir.glob("*.nii.gz")
        pred_data = nib.load(next(TS_pred_data)).get_fdata().astype(np.uint8)

        # Remap labels
        max_label = pred_data.max() + 1
        lookup = np.arange(max_label, dtype=np.uint8)
        for old, new in mapping_pred_labels.items():
            if old < max_label:
                lookup[old] = new
        remapped_pred_data = lookup[pred_data]

        # Load affine
        TS_affine_file = TS_probs_dir.glob("*.pkl")
        with open(next(TS_affine_file), 'rb') as f:
            affine = pickle.load(f)['nibabel_stuff']['reoriented_affine']

        # seg_path = results_per_vert[(results_per_vert["dataset"] == dataset) & (results_per_vert["case"] == patient)]["seg_path"].values[0]
        # seg = nib.load(seg_path)
        # gt_data = change_spacing(seg, resample, order=0, dtype=np.uint8).get_fdata()

        # Conformal prediction
        # Transpose and threshold
        probs_transposed = np.transpose(probs, (3, 2, 1, 0))  # (H, W, D, C)
        H, W, D, C = probs_transposed.shape
        # Apply per-label thresholds
        prob_thresholds = np.ones(C, dtype=np.float64)
        for label, q in q_hats.items():
            label = int(label)
            prob_thresholds[label] = 1.0 - q
        set_valued_mask = probs_transposed >= prob_thresholds  # shape (H, W, D, C)
        # Flatten and filter voxels with more than one label
        label_sets = set_valued_mask.reshape(-1, C)
        multilabel_mask = label_sets.sum(axis=1) > 1
        filtered_voxels = label_sets[multilabel_mask]  # shape (N_multi_voxels, C)
        # Create a voxel-wise mask of where multilabels occurred
        multilabel_indices = np.where(multilabel_mask)[0]
        coords = np.array(np.unravel_index(multilabel_indices, (H, W, D))).T  # shape (N, 3)
        # Build a mask of the same shape as set_valued_mask, but only marking multi-label locations
        multilabel_mask_3d = np.zeros((H, W, D, C), dtype=bool)
        for i, (x, y, z) in enumerate(coords):
            multilabel_mask_3d[x, y, z] = filtered_voxels[i]
        # Compute per-label uncertain volume and IoU
        for label in range(C):
            vert_name = vert_names.get(label, None)
            if vert_name is None:
                print(f"Label {label} not found in vert_names mapping.")
                continue
            uncertain_volume = multilabel_mask_3d[..., label]
            all_pred_volume = set_valued_mask[..., label]
            intersection = np.logical_and(uncertain_volume, all_pred_volume).sum()
            union = np.logical_or(uncertain_volume, all_pred_volume).sum()

            row_results = results_per_vert[(results_per_vert["dataset"] == dataset) & (results_per_vert["case"] == patient) & (results_per_vert["vertebra"] == vert_name)]
            if not row_results.empty:
                print(f"Updating results for dataset {dataset}, case {patient}, vertebra {vert_name}.")
                row_results = row_results.iloc[0]

                # add to the row a column for the uncertainty ratio
                results_per_vert.loc[(row_results.name), "uncertain_vol"] = uncertain_volume.sum()
                results_per_vert.loc[(row_results.name), "iou_uncertainty"] = intersection / union if union > 0 else 0.0
            else:
                # print(f"No results found for dataset {dataset}, case {patient}, vertebra {vert_name}.")
                continue   

        # Save updated results
        results_per_vert.to_csv(results_path, index=False)
        print(f"Results for case {case_id} saved successfully.")

    except Exception as e:
        print(f"Error processing patient {patient}: {e}")
        with open(logs_dir / "CP_evaluation_errors.log", "a") as log_file:
            log_file.write(f"Error processing patient {patient}: {e}\n")
        