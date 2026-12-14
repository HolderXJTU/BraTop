"""Validated feature bundles and frozen, versioned image/text teacher extraction."""
from __future__ import annotations
import csv
import json
from pathlib import Path
import numpy as np
import torch
from .provenance import sha256, digest_json, write_json


def read_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_rows(path, rows):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("Cannot write an empty manifest")
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)


def load_bundle(path, require_targets=True, validate=True):
    from .data import validate_manifest, load_manifest
    path = Path(path)
    rows = load_manifest(path / "samples.csv")
    metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    with np.load(path / "features.npz", allow_pickle=False) as f:
        arrays = {k: f[k] for k in f.files}
    required = ["fmri", "sample_ids", "stimulus_ids"]
    if require_targets:
        required += ["image_features", "text_features"]
    for key in required:
        if key not in arrays or len(arrays[key]) != len(rows):
            raise ValueError(f"Missing or unaligned bundle field: {key}")
    protocol=metadata.get("protocol_id")=="tod_reanalysis_2026"
    if protocol:
        if any(r.get("protocol_id")!="tod_reanalysis_2026" or r.get("qc_status")!="pass" for r in rows):
            raise ValueError("Prepared protocol bundle requires observed QC-passed protocol records only")
        if any(r.get("acquisition_status")=="planned" for r in rows): raise ValueError("Planned acquisitions cannot enter model bundles")
    for key in ("fmri", "image_features", "text_features"):
        allow_invalid_voxels=key=="fmri" and protocol
        if key in arrays and (arrays[key].ndim != 2 or (not allow_invalid_voxels and not np.isfinite(arrays[key]).all())):
            raise ValueError(f"{key} must be a finite 2D array")
    for key, field in (("sample_ids", "sample_id"), ("stimulus_ids", "stimulus_id")):
        if arrays[key].astype(str).tolist() != [r[field] for r in rows]:
            raise ValueError(f"{key} order differs from samples.csv")
    if not metadata.get("voxel_order") or not metadata.get("provenance"):
        raise ValueError("metadata requires voxel_order and provenance")
    if require_targets and not metadata.get("synthetic", False):
        validate_teacher_identity(metadata.get("teacher_identity"))
    if validate and require_targets:
        validate_manifest(rows, dataset=metadata["dataset"], require_seen=any(r["split"] == "seen_test" for r in rows))
    fingerprint = digest_json({name: sha256(path / name) for name in ("features.npz", "samples.csv", "metadata.json")})
    return {"arrays": arrays, "rows": rows, "metadata": metadata, "fingerprint": fingerprint}


def prepare_bundle(manifest, fmri, teacher_features, metadata, output):
    """Join fMRI by sample ID and teacher features by stimulus ID."""
    from .data import load_manifest
    rows = load_manifest(manifest)
    if any(r.get("protocol_id")=="tod_reanalysis_2026" for r in rows):
        if any(r.get("qc_status")=="pending" for r in rows): raise ValueError("Complete QC before preparing data")
        rows=[r for r in rows if r.get("qc_status")=="pass"]
        if not rows: raise ValueError("No QC-passed responses")
    ids = [r["sample_id"] for r in rows]
    with np.load(fmri, allow_pickle=False) as f:
        if "sample_ids" not in f or "fmri" not in f:
            raise ValueError("fMRI NPZ needs fmri and sample_ids")
        fids = f["sample_ids"].astype(str).tolist()
        if len(set(fids)) != len(fids):
            raise ValueError("Duplicate fMRI sample IDs")
        lookup = {v: i for i, v in enumerate(fids)}
        values = f["fmri"][[lookup[s] for s in ids]]
    with np.load(teacher_features, allow_pickle=False) as f:
        tids = f["stimulus_ids"].astype(str).tolist()
        if len(set(tids)) != len(tids):
            raise ValueError("Duplicate teacher stimulus IDs")
        lookup = {v: i for i, v in enumerate(tids)}
        order = [lookup[r["stimulus_id"]] for r in rows]
        image_features = f["image_features"][order]; text_features = f["text_features"][order]
    meta = json.loads(Path(metadata).read_text(encoding="utf-8"))
    teacher_meta = Path(teacher_features).with_suffix(".json")
    if teacher_meta.exists():
        info = json.loads(teacher_meta.read_text(encoding="utf-8"))
        if info.get("npz_sha256") != sha256(teacher_features):
            raise ValueError("Teacher cache metadata does not match NPZ checksum")
        meta["teacher_identity"] = info["teacher_identity"]
        meta["teacher_cache_metadata_sha256"] = sha256(teacher_meta)
    if not meta.get("synthetic", False): validate_teacher_identity(meta.get("teacher_identity"))
    meta["source_hashes"] = {str(Path(p).resolve()): sha256(p) for p in (manifest, fmri, teacher_features, metadata)}
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in ("features.npz", "samples.csv", "metadata.json")):
        raise FileExistsError("Output bundle already exists; choose a new path")
    write_rows(output / "samples.csv", rows)
    np.savez_compressed(output / "features.npz", fmri=values.astype(np.float32), image_features=image_features.astype(np.float32), text_features=text_features.astype(np.float32), sample_ids=np.asarray(ids), stimulus_ids=np.asarray([r["stimulus_id"] for r in rows]))
    write_json(output / "metadata.json", meta)
    return {"output": str(output), "fingerprint": load_bundle(output)["fingerprint"]}


@torch.no_grad()
def cache_teachers(manifest, output, image_model, image_revision, text_model, text_revision, prompt, batch_size=16, device="cpu", local_files_only=False):
    """Cache frozen ViT CLS features and CLIP features of category text."""
    output = Path(output)
    if output.suffix != ".npz": raise ValueError("Teacher cache output must end in .npz")
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModel, AutoTokenizer, CLIPTextModelWithProjection
    if not all((image_model, image_revision, text_model, text_revision, prompt)):
        raise ValueError("Both teachers require explicit identities/revisions and category prompt")
    if "{category}" not in prompt:
        raise ValueError("prompt must contain {category}")
    rows = read_rows(manifest); stimuli = {}
    for row in rows:
        key = row["stimulus_id"]
        if key in stimuli and any(stimuli[key][k] != row[k] for k in ("image_path", "category")):
            raise ValueError(f"Inconsistent image or category for {key}")
        stimuli[key] = row
    rows = [stimuli[k] for k in sorted(stimuli)]
    opts = {"local_files_only": local_files_only, "trust_remote_code": False}
    ip = AutoImageProcessor.from_pretrained(image_model, revision=image_revision, **opts)
    im = AutoModel.from_pretrained(image_model, revision=image_revision, **opts).to(device).eval()
    tp = AutoTokenizer.from_pretrained(text_model, revision=text_revision, **opts)
    tm = CLIPTextModelWithProjection.from_pretrained(text_model, revision=text_revision, **opts).to(device).eval()
    image_out, text_out, image_hashes = [], [], {}
    for start in range(0, len(rows), batch_size):
        chunk = rows[start:start + batch_size]; images = []
        for row in chunk:
            path = Path(row["image_path"])
            if not path.is_absolute():
                path = Path(manifest).parent / path
            image_hashes[row["stimulus_id"]] = sha256(path)
            with Image.open(path) as img:
                images.append(img.convert("RGB"))
        inputs = ip(images=images, return_tensors="pt").to(device)
        out = im(**inputs)
        # Use the ViT CLS token.
        if not hasattr(out, "last_hidden_state"):
            raise ValueError("image_model must expose ViT last_hidden_state")
        image_out.append(out.last_hidden_state[:, 0].float().cpu().numpy())
        tokens = tp([prompt.format(category=r["category"]) for r in chunk], padding=True, truncation=True, return_tensors="pt").to(device)
        text_out.append(tm(**tokens).text_embeds.float().cpu().numpy())
    output = Path(output); output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    np.savez_compressed(output, stimulus_ids=np.asarray([r["stimulus_id"] for r in rows]), image_features=np.concatenate(image_out), text_features=np.concatenate(text_out))
    identity = {"image_model": image_model, "image_revision": image_revision, "text_model": text_model, "text_revision": text_revision, "prompt": prompt, "pooling": "image CLS; CLIP projected text", "image_processor": ip.to_dict(), "image_resolved_commit": getattr(im.config, "_commit_hash", None), "text_resolved_commit": getattr(tm.config, "_commit_hash", None)}
    info = {"teacher_identity": identity, "prompt_sha256": digest_json(prompt), "manifest_sha256": sha256(manifest), "image_sha256": image_hashes, "npz_sha256": sha256(output)}
    write_json(output.with_suffix(".json"), info)
    return info


def validate_teacher_identity(identity):
    required = ("image_model", "image_revision", "text_model", "text_revision", "prompt", "pooling")
    if not isinstance(identity, dict) or any(not identity.get(k) for k in required):
        raise ValueError("Real features require teacher_identity with image/text models, revisions, prompt and pooling")


def build_candidate_bank(teachers, inventory, output):
    """Join candidate_id,stimulus_id CSV to a checksummed frozen teacher cache."""
    output = Path(output)
    if output.suffix != ".npz": raise ValueError("Candidate output must end in .npz")
    if output.exists(): raise FileExistsError(output)
    info = json.loads(Path(teachers).with_suffix(".json").read_text(encoding="utf-8"))
    validate_teacher_identity(info.get("teacher_identity"))
    if info.get("npz_sha256") != sha256(teachers): raise ValueError("Teacher cache checksum mismatch")
    rows = read_rows(inventory); ids = [r["candidate_id"] for r in rows]
    if not ids or len(set(ids)) != len(ids): raise ValueError("Candidate IDs must be nonempty and unique")
    with np.load(teachers, allow_pickle=False) as f:
        lookup = {str(v): i for i, v in enumerate(f["stimulus_ids"])}
        indices = [lookup[r["stimulus_id"]] for r in rows]
        image = f["image_features"][indices]; text = f["text_features"][indices]
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, candidate_ids=np.asarray(ids), image_features=image, text_features=text)
    meta={"teacher_identity": info["teacher_identity"], "npz_sha256": sha256(output), "teacher_cache_sha256": sha256(teachers), "inventory_sha256": sha256(inventory)}
    if any(r.get("protocol_id")=="tod_reanalysis_2026" for r in rows):
        phases={r.get("evaluation_phase") for r in rows}
        if len(rows)!=420 or len(phases)!=1 or next(iter(phases)) not in {"validation","main_test"}: raise ValueError("Protocol gallery must have 420 candidates and one evaluation phase")
        meta.update(protocol_id="tod_reanalysis_2026",evaluation_phase=next(iter(phases)),inventory=rows)
    write_json(output.with_suffix(".json"), meta)
    return {"output": str(output), "candidates": len(ids)}
