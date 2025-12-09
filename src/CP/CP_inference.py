import numpy as np
import nibabel as nib
import pickle 
import pandas as pd
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm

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

# Constants
resample = 1.5
alpha = 0.05

results_folder = Path("/nfs/centipede/Blanca/tmp_CP/data_calibration_500_exp")
results_folder.mkdir(parents=True, exist_ok=True)

logs_dir = results_folder / "logs"
logs_dir.mkdir(parents=True, exist_ok=True)

data_path = Path("/home/blanca/spine_project/SpineSeg_QC/data/CP_inference/data_inference_500_exp_NMDID.csv")
data = pd.read_csv(data_path)
patients = data["case"].unique()

results_per_vert_path = data_path.parent / "data_inference_500_exp_NMDID_per_vert.csv"
if results_per_vert_path.exists():
    results_per_vert = pd.read_csv(results_per_vert_path)
else:
    results_per_vert = pd.DataFrame(columns=["gt_path", "case", "dataset", "vertebra", "uncertain_vol", "iou_uncertainty"])    

tmp_folders = [
    "/nfs/centipede/Blanca/tmp_CP/data_calibration_500_exp",
]

all_conformity_scores = get_conf_scores_from_files(tmp_folders)

# Remove unwanted labels
for label in [str(i) for i in range(1, 8)]:
    all_conformity_scores.pop(label, None)

# Get q̂ per label
q_hats = {
    int(key): np.quantile(scores, 1 - alpha)
    for key, scores in all_conformity_scores.items()
}

for key, q in q_hats.items():
    print(f"Label {key}: Set-valued conformal prediction threshold (q̂): {q:.4f}")

conformity_scores_counts = {key: len(value) for key, value in all_conformity_scores.items()}
conformity_scores_counts = pd.DataFrame.from_dict(conformity_scores_counts, orient='index', columns=['count'])
conformity_scores_counts = conformity_scores_counts.sort_values(by='count', ascending=False)
print(conformity_scores_counts)

# 2. Process patients
for patient in tqdm(patients, total=len(patients)):
    try:
        print(f"Processing patient: {patient}")
        # check if the patient is in the results_per_vert
        if results_per_vert[results_per_vert["case"] == patient].shape[0] > 0:
            print(f"Patient {patient} already processed, skipping.")
            continue
        
        case_id = patient.replace("_seg.nii", "")
        dataset = data.loc[data["case"] == patient, "dataset"].values[0]
        
        # Load predicted probabilities and segmentation
        TS_probs_dir = Path(f"/data/blanca/NMDID_hr_TotalSegmentator_probs/{case_id}")
        if not TS_probs_dir.exists():
            TS_probs_dir = Path(f"/data2/blanca/NMDID_hr_TotalSegmentator_probs/{case_id}")
        if not TS_probs_dir.exists():
            print(f"Skipping {case_id} as the directory does not exist.")
            with open(logs_dir / "CP_evaluation.log", "a") as log_file:
                log_file.write(f"Skipping {case_id} as the directory does not exist.\n")
            continue
        Ts_probs_file = TS_probs_dir.glob("*.npz")
        probs = np.load(next(Ts_probs_file))["probabilities"]
        probs = probs[top_to_bottom_order]

        # Load affine
        TS_affine_file = TS_probs_dir.glob("*.pkl")
        with open(next(TS_affine_file), 'rb') as f:
            affine = pickle.load(f)['nibabel_stuff']['reoriented_affine']

        og_seg_path = data[(data["dataset"] == dataset) & (data["case"] == patient)]["gt_path"].values[0]
        og_seg = nib.load(og_seg_path)
        gt_data = change_spacing(og_seg, resample, order=0, dtype=np.uint8).get_fdata()

        # Conformal prediction
        # Transpose and threshold
        probs_transposed = np.transpose(probs, (3, 2, 1, 0))  # (H, W, D, C)
        H, W, D, C = probs_transposed.shape
        # Apply per-label thresholds
        prob_thresholds = np.ones(C, dtype=np.float64)
        for label, q in q_hats.items():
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

            new_row = {
                "gt_path": og_seg_path,
                "case": patient,
                "dataset": dataset,
                "vertebra": vert_name,
                "uncertain_vol": uncertain_volume.sum(),
                "iou_uncertainty": intersection / union if union > 0 else 0.0
            }
            results_per_vert = pd.concat([results_per_vert, pd.DataFrame([new_row])], ignore_index=True)  

        # Save updated results
        results_per_vert.to_csv(results_per_vert_path, index=False)
        print(f"Results for case {case_id} saved successfully.")
    
    except Exception as e:
        print(f"Error processing case {case_id}: {e}")
        with open(logs_dir / "CP_evaluation_errors.log", "a") as log_file:
            log_file.write(f"Error processing case {case_id}: {e}\n")
        continue
