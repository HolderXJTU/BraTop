# BraTop

Code for **“BraTop: Visual-Semantic Topology Learning Facilitates Generalizable Object Decoding from Brain Activity”**.

BraTop learns visual and semantic representations from fMRI responses for object classification and retrieval. It combines a voxel-patch Transformer, visual-semantic topology learning, and **Topology-nodes Graph Enhancement (TGE)**. At inference, query responses are decoded against a fixed reference graph constructed from training samples.

## Datasets

The data interfaces cover **Topological Object Decoding (TOD)**, **Generic Object Decoding (GOD)**, and the **Natural Scenes Dataset (NSD)**. **Human Connectome Project (HCP)** data are supported for masked-voxel pretraining.

Public dataset information is available at:

- [Generic Object Decoding](https://github.com/KamitaniLab/GenericObjectDecoding)
- [Natural Scenes Dataset](https://cvnlab.slite.page/p/M3ZvPmfgU3/General-Information)
- [HCP Young Adult](https://www.humanconnectome.org/study/hcp-young-adult)

Dataset files are obtained separately. Downstream training reads a prepared bundle containing:

| File | Contents |
| --- | --- |
| `features.npz` | fMRI responses, sample IDs, stimulus IDs, and aligned image/text features. |
| `samples.csv` | Subject, acquisition, stimulus, annotation, and split records. |
| `metadata.json` | Dataset identity, voxel ordering, preprocessing provenance, and teacher-model identity. |

`prepare` joins fMRI responses by sample ID and teacher features by stimulus ID. Candidate galleries are constructed separately with `build-candidates`. Query bundles require fMRI responses and identifiers, while target labels are supplied separately to evaluation.

HCP pretraining reads an NPZ containing `fmri`, `sample_ids`, and `splits`, together with acquisition records and voxel metadata supplied through `--manifest` and `--metadata`.

TOD image allocation and acquisition checks are implemented in `data.py`. The `tod_reanalysis.yaml` configuration keeps validation and main-test galleries separate and requires main-test responses from independent runs. Normalization is fitted using training responses only.

## Preprocessing

The MATLAB pipeline in `preprocessing/` uses [SPM12](https://www.fil.ion.ucl.ac.uk/spm/software/spm12/) for run-level preprocessing and single-trial LS-S estimation. It includes motion correction, slice timing, spatial registration, nuisance regressors, and motion-quality checks. The Python estimator uses fixed AR(1) whitening and is separate from SPM covariance estimation.

`preprocessing.py` provides ROI extraction, training-set normalization, and Python GLM utilities.

## Pretrained Models

BraTop uses frozen **ViT image features** and **CLIP text features** as training targets. `cache-teachers` extracts the ViT CLS representation and projected CLIP embeddings of category text. Teacher identifiers, revisions, prompts, and file checksums are retained in the feature cache metadata.

HCP pretraining uses the masked voxel autoencoder in `models.py`. Downstream training accepts its checkpoint through `--initialize` and transfers the encoder parameters. The MAE decoder is excluded from transfer.

## Environment

Python **3.10 or later** and PyTorch **2.2 or later** are required. From the repository root:

```bash
conda create -n bratop python=3.10 -y
conda activate bratop
python -m pip install -e .
```

Install the optional dependencies for teacher-feature extraction and dataset utilities with:

```bash
python -m pip install -e ".[teachers,datasets]"
```

The MATLAB preprocessing pipeline additionally requires MATLAB and SPM12.

## Code Structure

```text
configs/
    base.yaml
    god.yaml
    hcp_pretrain.yaml
    nsd.yaml
    tod.yaml
    tod_reanalysis.yaml
preprocessing/
    bratop_spm_helpers.m
    spm12_bratop.m
src/bratop/
    __init__.py
    __main__.py
    annotations.py
    cli.py
    config.py
    data.py
    evaluation.py
    features.py
    models.py
    preprocessing.py
    provenance.py
    training.py
    workflow.py
pyproject.toml
```

## Training and Inference

The command-line interface exposes data preparation, training, and evaluation:

```bash
bratop --help
bratop prepare --help
bratop pretrain --help
bratop train --help
bratop export-reference --help
bratop infer --help
bratop evaluate --help
```

Use `--initialize` for encoder transfer and `--resume` to continue from `last.pt` in the same run directory. Inference supports visual or semantic candidate matching, while the TOD reanalysis protocol uses visual matching. Test labels do not enter model prediction or reference-graph construction.

## Release Contents

This repository contains model, preprocessing, training, inference, and evaluation source code with dataset configurations.
