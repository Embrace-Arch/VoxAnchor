import re

# Define placeholders for dataset paths
CAMBRIAN_737K = {
    "annotation_path": "PATH_TO_CAMBRIAN_737K_ANNOTATION",
    "data_path": "",
}

CAMBRIAN_737K_PACK = {
    "annotation_path": f"PATH_TO_CAMBRIAN_737K_ANNOTATION_PACKED",
    "data_path": f"",
}

MP_DOC = {
    "annotation_path": "PATH_TO_MP_DOC_ANNOTATION",
    "data_path": "PATH_TO_MP_DOC_DATA",
}

CLEVR_MC = {
    "annotation_path": "PATH_TO_CLEVR_MC_ANNOTATION",
    "data_path": "PATH_TO_CLEVR_MC_DATA",
}

VIDEOCHATGPT = {
    "annotation_path": "PATH_TO_VIDEOCHATGPT_ANNOTATION",
    "data_path": "PATH_TO_VIDEOCHATGPT_DATA",
}

VSTI_TRAIN_DATA = {
    "annotation_path": "**/**/vstibench_train_corrected.jsonl",
    "data_path": "**/**/video_features",  # Can be empty if paths are in annotations
}

VSI_TRAIN_DATA = {
    "annotation_path": "**/**/VSI-590K/vsi_590k_video_only.jsonl",
    "data_path": "**/**/VSI-590K",  # Can be empty if paths are in annotations
}

VLM3R_VSI_TRAIN_DATA={
    "annotation_path": "**/**/vlm3r_vsibench_train.json",
    "data_path": "**/**/VSI-590K", 
}

ScanAQ_SQA3D_TRAIN_DATA={
    "annotation_path": "**/**/ScanAQ_SQA3D_train/sqa3d_scanqa_merged.jsonl",
    "data_path": "**/**/video_features", 
}

data_dict = {
    "cambrian_737k": CAMBRIAN_737K,
    "cambrian_737k_pack": CAMBRIAN_737K_PACK,
    "mp_doc": MP_DOC,
    "clevr_mc": CLEVR_MC,
    "videochatgpt": VIDEOCHATGPT,
    "vsti_train_data":VSTI_TRAIN_DATA,
    "vsi_train_data":VSI_TRAIN_DATA,
    "vlm3r_vsi_train_data":VLM3R_VSI_TRAIN_DATA,
    "scanaq_sqa3d_train_data":ScanAQ_SQA3D_TRAIN_DATA
}




def parse_sampling_rate(dataset_name):
    match = re.search(r"%(\d+)$", dataset_name)
    if match:
        return int(match.group(1)) / 100.0
    return 1.0


def data_list(dataset_names):
    config_list = []
    for dataset_name in dataset_names:
        sampling_rate = parse_sampling_rate(dataset_name)
        dataset_name = re.sub(r"%(\d+)$", "", dataset_name)
        if dataset_name in data_dict.keys():
            config = data_dict[dataset_name].copy()
            config["sampling_rate"] = sampling_rate
            config_list.append(config)
        else:
            raise ValueError(f"do not find {dataset_name}")
    return config_list


if __name__ == "__main__":
    dataset_names = ["cambrian_737k"]
    configs = data_list(dataset_names)
    for config in configs:
        print(config)
