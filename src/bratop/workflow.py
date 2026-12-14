"""File-based entry points for preprocessing, annotations and evaluation utilities."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from .features import read_rows, write_rows
from .provenance import write_json, sha256, digest_json


def protocol_plan_files(inventory,output):
    from .data import create_image_plan, create_test_schedule, candidate_inventory
    plan,report=create_image_plan(read_rows(inventory))
    output=Path(output)
    if output.exists() and any(output.iterdir()): raise FileExistsError("Choose an empty plan output directory")
    output.mkdir(parents=True,exist_ok=True)
    write_rows(output/"image_plan.csv",plan)
    write_rows(output/"independent_test_schedule.PLANNED.csv",create_test_schedule(plan))
    write_rows(output/"validation_candidates.csv",candidate_inventory(plan,"validation"))
    write_rows(output/"main_test_candidates.csv",candidate_inventory(plan,"main_test"))
    report["source_inventory_sha256"]=sha256(inventory);write_json(output/"plan_report.json",report)
    return {"output":str(output),**report}


def protocol_assign_file(acquisitions,plan,output):
    from .data import assign_responses, validate_protocol_manifest
    rows=assign_responses(read_rows(acquisitions),read_rows(plan))
    write_rows(output,rows);report=validate_protocol_manifest(rows)
    write_json(str(output)+".audit.json",report)
    return report


def extract_spm_betas(mapping, manifest, roi_mask, metadata, output):
    """Import SPM canonical trial betas by explicit subject/run/trial identity."""
    from .preprocessing import extract_roi
    from .data import validate_manifest, load_manifest
    records = json.loads(Path(mapping).read_text(encoding="utf-8"))
    if isinstance(records, dict): records = [records]
    key = lambda r: tuple(str(r[k]) for k in ("subject_id", "run_id", "trial_id"))
    by_trial = {key(r): r for r in records}
    rows = load_manifest(manifest)
    if len(by_trial) != len(records) or {key(r) for r in rows} != set(by_trial):
        raise ValueError("SPM beta mappings and manifest must have exactly matching unique trial identities")
    meta = json.loads(Path(metadata).read_text(encoding="utf-8"))
    if not meta.get("provenance"): raise ValueError("Provide actual spatial/GLM provenance")
    protocol=meta.get("protocol_id")=="tod_reanalysis_2026"
    for row in rows:
        record = by_trial[key(row)]
        if record.get("split") != row["split"] or not record.get("source_volumes"):
            raise ValueError("SPM mapping must retain matching split and complete source volumes")
        row["source_volumes"] = json.dumps(record["source_volumes"])
        if protocol:
            if record.get("protocol_id")!="tod_reanalysis_2026" or record.get("acquisition_phase")!=row.get("acquisition_phase") or record.get("image_partition")!=row.get("image_partition"):
                raise ValueError("SPM mapping analysis protocol/phase/image partition mismatch")
            if record.get("qc_status") not in {"pass","excluded"}: raise ValueError("Actual SPM run QC is required")
            row["qc_status"]=record["qc_status"]
            row["beta_file"]=record.get("beta_path","") or ""
    validate_manifest(rows, dataset=meta["dataset"])
    all_rows=rows
    if protocol: rows=[r for r in rows if r["qc_status"]=="pass"]
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    if protocol: write_rows(output/"all_responses_qc.csv",all_rows)
    if not rows: return {"output":str(output),"status":"all_runs_excluded","trials":0,"observed_responses":len(all_rows)}
    values = []; indices = None; sources = {}
    for row in rows:
        record = by_trial[key(row)]; path = Path(record["beta_path"])
        if not path.is_absolute(): path = Path(mapping).parent / path
        beta, roi = extract_roi(path, roi_mask, expected_voxel_indices=indices,allow_nonfinite=protocol)
        if len(beta) != 1: raise ValueError("Each beta_path must contain one 3D response")
        indices = roi["voxel_indices"]; values.append(beta[0]); sources[str(path)] = sha256(path)
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    if (output / "fmri.npz").exists(): raise FileExistsError(output / "fmri.npz")
    np.savez_compressed(output / "fmri.npz", fmri=np.stack(values), sample_ids=np.asarray([r["sample_id"] for r in rows]))
    write_rows(output / "samples.csv", rows)
    meta.update(voxel_order=roi["voxel_order_sha256"], roi=roi, beta_mapping_sha256=sha256(mapping), source_beta_sha256=sources, roi_mask_sha256=sha256(roi_mask))
    write_json(output / "metadata.json", meta)
    return {"output": str(output), "trials": len(rows), "voxels": len(indices)}


def preprocess_run(config_path, output):
    """Estimate trial betas from a spatially preprocessed NIfTI run."""
    from .config import load_config
    from .preprocessing import extract_roi, discard_initial_volumes, estimate_trial_betas, nuisance_matrix, tissue_mean_signal
    from .data import load_manifest
    cfg = load_config(config_path)
    required = ["nifti", "roi_mask", "events", "tr", "discard_initial", "highpass_seconds", "ar1", "oversampling", "spatial_preprocessing_provenance"]
    if any(k not in cfg or cfg[k] is None for k in required):
        raise ValueError("Fill preprocessing config from acquisition records: " + ", ".join(required))
    if cfg.get("already_spatially_preprocessed") is not True:
        raise ValueError("Python GLM accepts registered data only; use preprocessing/spm12_bratop.m first")
    signal, roi = extract_roi(cfg["nifti"], cfg["roi_mask"])
    events = load_manifest(cfg["events"])
    if len({r.get("subject_id") for r in events}) != 1 or len({r.get("run_id") for r in events}) != 1:
        raise ValueError("preprocess-run consumes exactly one subject/run")
    signal, events, volumes = discard_initial_volumes(signal, events, n_discard=cfg["discard_initial"], tr=cfg["tr"],onset_origin=cfg.get("onset_origin","original_scan"))
    volumes=volumes+cfg.get("source_volume_offset",0)
    protocol=cfg.get("protocol_id")=="tod_reanalysis_2026"
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    nuisance = None
    nuisance_names=None;qc=None
    if protocol:
        for k in ("motion_parameters","wm_probability","csf_probability","acquisition_phase","onset_origin"):
            if not cfg.get(k): raise ValueError(f"Protocol Python route requires {k}")
        if cfg.get("glm_method")!="lss" or cfg["oversampling"]!=48 or cfg.get("microtime_onset")!=25 or cfg["highpass_seconds"]!=128: raise ValueError("Protocol LS-S/microtime/highpass settings differ from supplied document")
        motion=np.loadtxt(cfg["motion_parameters"],ndmin=2)
        if len(motion)!=len(signal)+cfg["discard_initial"]: raise ValueError("Motion must align with input NIfTI scans")
        wm=tissue_mean_signal(cfg["nifti"],cfg["wm_probability"])[cfg["discard_initial"]:]
        csf=tissue_mean_signal(cfg["nifti"],cfg["csf_probability"])[cfg["discard_initial"]:]
        nuisance,nuisance_names,qc=nuisance_matrix(motion[cfg["discard_initial"]:],wm,csf)
        write_json(output/"motion_qc.json",{k:v for k,v in qc.items() if k not in {"motion24","spikes"}})
        if qc["exclude_run"]:
            for row in events: row.update(qc_status="excluded",protocol_id="tod_reanalysis_2026",acquisition_phase=cfg["acquisition_phase"])
            write_rows(output/"all_responses_qc.csv",events)
            return {"status":"excluded_by_motion_qc","output":str(output),"trials":0,"observed_responses":len(events)}
    elif cfg.get("nuisance"):
        nuisance = np.loadtxt(cfg["nuisance"], delimiter=cfg.get("nuisance_delimiter", ","), ndmin=2)
        if len(nuisance) != len(signal) + cfg["discard_initial"]:
            raise ValueError("Nuisance must align to original scans; discard handled by this command")
        nuisance = nuisance[cfg["discard_initial"]:]
    # A false cutoff disables high-pass filtering.
    cutoff = None if cfg["highpass_seconds"] is False else cfg["highpass_seconds"]
    betas, glm = estimate_trial_betas(signal, events, tr=cfg["tr"], nuisance=nuisance, highpass_seconds=cutoff, ar1=cfg["ar1"], oversampling=cfg["oversampling"], source_volume_indices=volumes,method=cfg.get("glm_method","lsa"),microtime_onset=cfg.get("microtime_onset",1),protocol_id=cfg.get("protocol_id"),acquisition_phase=cfg.get("acquisition_phase"))
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    if (output / "fmri.npz").exists(): raise FileExistsError(output / "fmri.npz")
    for r in events:
        r["source_volumes"] = json.dumps(glm["source_volumes"])
        if protocol:r.update(protocol_id="tod_reanalysis_2026",acquisition_phase=cfg["acquisition_phase"],qc_status="pass")
    np.savez_compressed(output / "fmri.npz", fmri=betas, sample_ids=np.asarray([r["sample_id"] for r in events]))
    write_rows(output / "samples.csv", events)
    sources = {str(cfg[k]): sha256(cfg[k]) for k in ("nifti", "roi_mask", "events")}
    metadata = {"dataset": cfg["dataset"], "voxel_order": roi["voxel_order_sha256"], "roi": roi, "provenance": {"implementation": "python_trial_glm_fixed_ar1", "spatial": cfg["spatial_preprocessing_provenance"], "glm": glm, "source_sha256": sources, "config_sha256": sha256(config_path)}}
    if protocol:
        metadata["protocol_id"]="tod_reanalysis_2026"
        metadata["provenance"]["nuisance_columns"]=nuisance_names
    write_json(output / "metadata.json", metadata)
    return {"output": str(output), "responses": len(events), "voxels": betas.shape[1], "implementation": metadata["provenance"]["implementation"]}


def annotation_action(action, input_path, output, decisions=None, config=None, responses=None, field="structure"):
    from . import annotations as a
    if action == "template":
        ids = [r["stimulus_id"] for r in read_rows(input_path)]
        a.make_rater_template(ids, output); return {"output": str(output), "images": len(ids), "labels_filled": False}
    if action == "agreement":
        result = a.rater_agreement(read_rows(input_path), field=field)
    elif action == "adjudicate":
        if not decisions: raise ValueError("--decisions required")
        result = a.adjudicate_annotations(read_rows(input_path), json.loads(Path(decisions).read_text(encoding="utf-8")))
    elif action == "qwen-export":
        from .config import load_config
        if not config: raise ValueError("--config required (explicit model/revision/temperature)")
        return a.export_qwen_requests(read_rows(input_path), output, **load_config(config))
    elif action == "qwen-import":
        if not decisions or not responses: raise ValueError("--decisions and --responses required")
        requests = [json.loads(s) for s in Path(input_path).read_text(encoding="utf-8").splitlines() if s.strip()]
        answers = [json.loads(s) for s in Path(responses).read_text(encoding="utf-8").splitlines() if s.strip()]
        result = a.import_qwen_annotations(requests, answers, json.loads(Path(decisions).read_text(encoding="utf-8")))
    else: raise ValueError(action)
    write_json(output, result); return {"output": str(output), "action": action}


def evaluate_retrieval(predictions, relevance_path, output):
    from .evaluation import retrieval_metrics
    with np.load(predictions, allow_pickle=False) as f:
        scores = f["scores"]; queries = f["sample_ids"].astype(str).tolist(); candidates = f["candidate_ids"].astype(str).tolist()
    with np.load(relevance_path, allow_pickle=False) as f:
        if f["sample_ids"].astype(str).tolist() != queries or f["candidate_ids"].astype(str).tolist() != candidates:
            raise ValueError("Relevance IDs/order must match the complete fixed score matrix")
        relevance = f["relevance"]
    result = retrieval_metrics(scores, relevance, ks=tuple(k for k in (1, 5, 10) if k <= len(candidates)))
    write_json(output, result); return result


def statistics_file(input_path, output):
    from .evaluation import summarize_repeated_runs, paired_comparison, holm_correction
    data = json.loads(Path(input_path).read_text(encoding="utf-8"))
    # Both matrices: participant x training seed, same ordered participants/seeds.
    methods = data["methods"]; baseline = data["baseline"]
    n_subjects = len(data["subject_ids"]); n_seeds = len(data["seed_ids"])
    if len(set(data["subject_ids"])) != n_subjects or len(set(data["seed_ids"])) != n_seeds:
        raise ValueError("Subject and seed IDs must be unique")
    if any(np.asarray(v).shape != (n_subjects, n_seeds) for v in methods.values()):
        raise ValueError("Every method requires the same participant x seed shape")
    result = {"summary": {name: summarize_repeated_runs(v) for name, v in methods.items()}, "comparisons": {}}
    for name, values in methods.items():
        if name != baseline:
            result["comparisons"][name] = paired_comparison(values, methods[baseline])
    # Save raw comparisons; Holm applied to the explicitly declared comparison family.
    comparisons = result["comparisons"]
    if comparisons:
        names = list(comparisons)
        result["holm"] = {"comparison_order": names, **holm_correction([comparisons[name]["p_value"] for name in names])}
    result["subject_ids"] = data["subject_ids"]; result["seed_ids"] = data["seed_ids"]
    write_json(output, result); return result


def benchmark_checkpoint(checkpoint, queries, candidates, output, device="cpu", repetitions=20):
    import torch
    from .models import BraTop
    from .features import load_bundle
    from .training import normalize
    from .provenance import load_checkpoint
    from .evaluation import benchmark_model
    ck = load_checkpoint(checkpoint, device)
    if "reference_fmri" not in ck: raise ValueError("Use full training checkpoint for reference preparation measurement")
    model = BraTop(**ck["model_args"]).to(device); model.load_state_dict(ck["model"])
    q = load_bundle(queries, require_targets=False, validate=False)
    if q["metadata"]["voxel_order"] != ck["voxel_order"] or any(r["subject_id"] != ck["subject"] for r in q["rows"]):
        raise ValueError("Benchmark query subject/voxel order mismatch")
    x = torch.as_tensor(normalize(q["arrays"]["fmri"], ck["normalizer"]), device=device)
    with np.load(candidates, allow_pickle=False) as f: features = torch.as_tensor(f["image_features"], dtype=torch.float32, device=device)
    result = benchmark_model(model, ck["reference_fmri"], x, features, repetitions=repetitions)
    write_json(output, result); return result
