import numpy as np
from pathlib import Path
from typing import Union, List
from collections import defaultdict


def get_conf_scores_from_files(tmp_folders: Union[List[str], str]):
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
            if j == 0 and i == 0:
                el_1 = data_batch.files[0]
                per_case_data = data_batch[el_1].shape == ()
                if not per_case_data:
                    conformity_scores = dict(data_batch)
                    for key, value in conformity_scores.items():
                        all_conformity_scores[key] = value.tolist()
                else:
                    # loop over each case
                    for file in data_batch.files:
                        conformity_scores = dict(data_batch[file].item())
                        for key, value in conformity_scores.items():
                            all_conformity_scores[key].extend(value)
            else:
                if not per_case_data:
                    conformity_dict = dict(data_batch)
                    for key, value in conformity_dict.items():
                        if key in all_conformity_scores:
                            all_conformity_scores[key].extend(conformity_dict[key].tolist())
                        else:
                            all_conformity_scores[key] = conformity_dict[key].tolist()
                else:
                    for case in data_batch.files:
                        conformity_dict = dict(data_batch[case].item())
                        for key, value in conformity_dict.items():
                            if key in all_conformity_scores:
                                all_conformity_scores[key].extend(value)
                            else:
                                all_conformity_scores[key] = value

    return all_conformity_scores
