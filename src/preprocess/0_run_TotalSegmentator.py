"""
Run TotalSegmentator on ct scans to generate segmentations for the spine: Spine, Vertebral Bodies, Processes and Discs.
This script also generates meshes for each vertebrae.
"""

from pathlib import Path
import nibabel as nib
import logging
from rich.logging import RichHandler
from tqdm import tqdm
import pandas as pd
from typing import Union
import numpy as np
import pyvista as pv

from deepdrr import Volume
import killeengeo as geo
from totalsegmentator.python_api import totalsegmentator

logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    handlers=[RichHandler()],
)
logger = logging.getLogger(__name__)

TS_label_mapping = {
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

vertebrae_label_mapping = {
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

def create_inferior_planes(meshes_folder: Path, vertebrae_label: int):

    vertebrae_name = vertebrae_label_mapping[vertebrae_label]
    vb_mesh_path = meshes_folder / f"body_{vertebrae_name}.stl"
    if not vb_mesh_path.exists():
        return
    vb_mesh = pv.read(vb_mesh_path)
    vb_centroid = np.array(vb_mesh.center)
    # check if there is a vertebra that is bellow that
    inf_vert_file = meshes_folder / f"body_{vertebrae_label_mapping[vertebrae_label + 1]}.stl" if vertebrae_label < 24 else None
    sup_vert_file = meshes_folder / f"body_{vertebrae_label_mapping[vertebrae_label - 1]}.stl" if vertebrae_label > 1 else None
    if inf_vert_file is not None and inf_vert_file.is_file():
        inf_vert_mesh = pv.read(inf_vert_file)
        inf_centroid = np.array(inf_vert_mesh.center)
        vb_to_inf_vb = inf_centroid - vb_centroid
        norm_vb_to_inf_vb = vb_to_inf_vb / np.linalg.norm(vb_to_inf_vb)
        # save the point as a numpy array
        np.save(
            meshes_folder / f"normal_SI_{vertebrae_name}.npy",
            norm_vb_to_inf_vb,
        )
    elif sup_vert_file is not None and sup_vert_file.is_file():
        logger.warning(f"Missing inferior vertebra for {vb_mesh_path}. Obtaining the vector based on the superior neightbor.")
        sup_vert_mesh = pv.read(sup_vert_file)
        sup_centroid = np.array(sup_vert_mesh.center)
        sup_vb_to_inf = vb_centroid - sup_centroid
        norm_sup_vb_to_inf = sup_vb_to_inf / np.linalg.norm(sup_vb_to_inf)
        # save the point as a numpy array
        np.save(
            meshes_folder / f"normal_SI_{vertebrae_name}.npy",
            norm_sup_vb_to_inf,
        )
    else:
        logger.warning(f"Missing {inf_vert_file} and {sup_vert_file} for {vb_mesh_path}. Skipping.")
        return


def run_TS(scan_path: Path, 
           out_dir: Path, 
           dataset: Path, 
           case_name: str, 
           cases_to_process: pd.DataFrame = None):
    
    case_name = case_name.split("_seg")[0]
    
    # if cases_to_process is not None:
    #     if case_name not in cases_to_process["case"].values:
    #         logger.info(f"Case {case_name} not in cases to process, skipping...")
    #         return

    # create the output path
    if dataset is None:
        output_dir = out_dir / case_name
    else:
        output_dir = out_dir / dataset.name / case_name
        
    output_dir.mkdir(parents=True, exist_ok=True)
    segs_output_dir = output_dir / "segmentations"
    if segs_output_dir.exists():
        logger.info(f"Segmentations directory {segs_output_dir} already exists, skipping...")
        return
    
    output_path = output_dir / scan_path.name
    save_probabilities_dir = output_dir / Path(str(case_name) + "_probs.npz")
    if save_probabilities_dir.exists():
        logger.info(f"Probabilities file {save_probabilities_dir} already exists, skipping...")
        return
    
    if output_path.exists():
        logger.info(f"Output file {output_path} already exists, skipping...")
        # move all the files into a segmentations folder
        segs_output_dir.mkdir(parents=True, exist_ok=True)
        for file in output_dir.glob("*"):
            if file.is_file() and file.name != "segmentations":
                scan_name = scan_path.name.replace(".nii.gz", "")
                if file.name.endswith(".npz") or file.name.endswith(".pkl"):
                    file_name = file.name.replace(scan_name, "spine")
                elif file.name.endswith(".nii.gz"):
                    file_name = file.name.replace(scan_name, "spine.seg")
                else:
                    logger.warning(f"Unknown file type {file.name}")
                    file_name = scan_path.name

                file.rename(segs_output_dir / file_name)
        logger.info(f"Moved files to {segs_output_dir}")
        seg_output_path = segs_output_dir / "spine.seg.nii.gz"
        spine_seg = nib.load(seg_output_path)

        if cases_to_process is not None:
            if case_name not in cases_to_process["case"].values:
                logger.info(f"Case {case_name} not in cases to process, skipping...")
                return
    else:
        segs_output_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Running TotalSegmentator on {scan_path}")
        seg_output_path = segs_output_dir / "spine.seg.nii.gz"
        save_probabilities_dir = segs_output_dir / "spine_probs.npz"
        spine_seg = totalsegmentator(scan_path, seg_output_path, ml=True, task='total', save_probabilities=save_probabilities_dir)

    # create the vertebral body segmentation and processes segmentations
    output_path_vb = segs_output_dir / "vb_spine.seg.nii.gz"
    vb_seg = totalsegmentator(scan_path, output_path_vb, ml=True, task='vertebrae_body')
    vb_seg_data = vb_seg.get_fdata().astype(int)
    vb_discs = (vb_seg_data == 2).astype(int)
    vb_seg_data = (vb_seg_data == 1).astype(int) # only keep the vertebral bodies
    spine_seg_data = spine_seg.get_fdata().astype(int)
    affine, header = spine_seg.affine, spine_seg.header
    # remap the vertebral data to the vertebrae_label_mapping
    spine_data = np.zeros(spine_seg_data.shape, dtype=int)

    # create a lookup table
    label_map = np.zeros(max(TS_label_mapping.values()) + 1, dtype=spine_data.dtype)
    for new_label, old_label in TS_label_mapping.items():
        label_map[old_label] = int(new_label)

    # apply mapping
    spine_data[:] = label_map[spine_seg_data]
    # save the spine segmentation
    spine_img = nib.Nifti1Image(spine_data, affine, header)
    nib.save(spine_img, seg_output_path) 
    
    # add labels to the vertebral bodies
    vb_seg_data = vb_seg_data * spine_data
    vb_seg_img = nib.Nifti1Image(vb_seg_data, affine, header)
    nib.save(vb_seg_img, output_path_vb)

    vb_discs_img = nib.Nifti1Image(vb_discs, affine, header)
    output_path_vb_discs = segs_output_dir / "vb_discs.seg.nii.gz"
    nib.save(vb_discs_img, output_path_vb_discs)

    # create the processes segmentation
    processes = (spine_data - vb_seg_data).astype(int)
    processes[spine_data == 0] = 0
    processes_img = nib.Nifti1Image(processes, affine, header)
    output_path_processes = segs_output_dir / "processes.seg.nii.gz"
    nib.save(processes_img, output_path_processes)

    logger.info(f"TotalSegmentator finished for {scan_path}, results saved to {output_dir}")

    # create the meshes
    meshes_dir = output_dir / "meshes"
    meshes_dir.mkdir(parents=True, exist_ok=True)

    for label in vertebrae_label_mapping.keys():
        vertebra_seg = (spine_data == label).astype(int)
        vb_seg = (vb_seg_data == label).astype(int)
        processes_seg = (processes == label).astype(int)
        if np.sum(vertebra_seg) > 100:
            vb_mesh = Volume(
                        data=vb_seg.astype(np.float32),
                        materials=dict(bone=vb_seg>0),
                        anatomical_from_IJK=geo.FrameTransform(affine),
                        anatomical_coordinate_system="RAS"
                    ).isosurface(decimation_points=5000, convert_to_LPS=True)
            vert_mesh = Volume(
                        data=vertebra_seg.astype(np.float32),
                        materials=dict(bone=vertebra_seg>0),
                        anatomical_from_IJK=geo.FrameTransform(affine),
                        anatomical_coordinate_system="RAS"
                    ).isosurface(decimation_points=5000, convert_to_LPS=True)
            processes_mesh = Volume(
                        data=processes_seg.astype(np.float32),
                        materials=dict(bone=processes_seg>0),
                        anatomical_from_IJK=geo.FrameTransform(affine),
                        anatomical_coordinate_system="RAS"
                    ).isosurface(decimation_points=5000, convert_to_LPS=True)
            
            # save all the meshes
            vertebra_name = vertebrae_label_mapping[label]
            vert_mesh_path = meshes_dir / f"{vertebra_name}.stl"
            vb_mesh_path = meshes_dir / f"body_{vertebra_name}.stl"
            processes_mesh_path = meshes_dir / f"processes_{vertebra_name}.stl"
            logger.info(f"Saving {vertebra_name} meshes for {case_name}")
            vert_mesh.save(vert_mesh_path)
            vb_mesh.save(vb_mesh_path)
            processes_mesh.save(processes_mesh_path)

    for vertebrae_label in vertebrae_label_mapping.keys():
        create_inferior_planes(meshes_dir, vertebrae_label)


def main():
    colon_dir = Path("/nfs/centipede/Blanca/datasets/Spine1K_raw/data/colon")
    covid_dir = Path("/nfs/centipede/Blanca/datasets/Spine1K_raw/data/COVID-19")
    HN_dir = Path("/nfs/centipede/Blanca/datasets/Spine1K_raw/data/HNSCC-3DCT-RT_neck")
    liver_dir = Path("/nfs/centipede/Blanca/datasets/Spine1K_raw/data/Liver")
    verse_dir = Path("/nfs/centipede/Blanca/datasets/Spine1K_raw/data/Verse")
    verse19_dir = Path("/nfs/centipede/Blanca/datasets/verse_raw/verse19")
    verse20_dir = Path("/nfs/centipede/Blanca/datasets/verse/processed/verse20/rawdata")
    NMDID_hr_dir = Path("/nfs/centipede/Blanca/datasets/NMDID_hr")
    TS_dir = Path("/nfs/centipede/Blanca/datasets/TotalSegmentator")

    out_dir = Path("/data/blanca/datasets/TotalSegmentator/TotalSegmentator_probs")
    # cases_to_process = pd.read_csv("/home/blanca/spine_project/SpineSeg_QC/data/CP_inference/data_inference_500_exp.csv")
    cases_to_process = None
    
    datasets = [TS_dir]
    for dataset in datasets:
        logger.info(f"Processing dataset {dataset.name}")
        # check if the files inside are .nii.gz files or folders
        if not any(dataset.glob("*.nii.gz")):
            # loop over the folders inside the dataset
            for case_folder in dataset.glob("*"):
                if case_folder.is_dir():
                    logger.info(f"Processing case {case_folder.name}")
                    subfolder = case_folder / "TORSO"
                    d = None
                    # loop over the .nii.gz files in the subfolder
                    for scan_path in tqdm(case_folder.glob("*.nii.gz"), desc=f"Processing scans in {case_folder.name}", total=len(list(case_folder.glob("*.nii.gz")))):
                        run_TS(scan_path, out_dir, d, case_folder.name, cases_to_process)
        else:
            # if the dataset is a folder with .nii.gz files, process them directly
            logger.info(f"Processing scans in {dataset.name}")
            # loop over the .nii.gz files in the dataset
            for scan_path in tqdm(dataset.glob("*.nii.gz"), desc="Processing scans", total=len(list(dataset.glob("*.nii.gz")))):
                run_TS(scan_path, out_dir, dataset, scan_path.name.split('.nii')[0], cases_to_process)
            
if __name__ == '__main__':
    main()