"""Subject-specific training; frozen reference exports; strict epoch-boundary resume."""
from __future__ import annotations
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from .config import validate_config
from .features import load_bundle
from .provenance import digest_json, write_json, cpu_tree, save_checkpoint, load_checkpoint, tensor_digest


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state["python"]); np.random.set_state(state["numpy"]); torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([x.cpu() for x in state["cuda"]])


def model_args(config, arrays, n_references, num_voxels=None):
    return dict(num_voxels=num_voxels if num_voxels is not None else arrays["fmri"].shape[1], n_references=n_references, image_dim=arrays["image_features"].shape[1], text_dim=arrays["text_features"].shape[1], encoder_config=config["encoder"], graph_config=config["graph"], **config["model"])


def _normalizer(x):
    mean = x.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = x.std(axis=0, dtype=np.float64).astype(np.float32)
    scale[scale < 1e-6] = 1.0
    return {"mean": mean, "scale": scale}


def normalize(x, state):
    if "retained_indices" in state:
        from .preprocessing import TrainStandardizer
        return TrainStandardizer.from_state_dict(state).transform(x)
    mean = np.asarray(state["mean"]); scale = np.asarray(state["scale"])
    if x.shape[-1] != len(mean):
        raise ValueError("Voxel dimension differs from training normalizer")
    return ((x - mean) / scale).astype(np.float32)


def protocol_candidate_features(path, plan, phase, source_metadata):
    from .data import candidate_inventory
    from .provenance import sha256
    expected=candidate_inventory(plan,phase)
    meta=json.loads(Path(path).with_suffix(".json").read_text(encoding="utf-8"))
    if meta.get("protocol_id")!="tod_reanalysis_2026" or meta.get("evaluation_phase")!=phase or meta.get("npz_sha256")!=sha256(path): raise ValueError("Protocol gallery identity/phase/checksum mismatch")
    if not source_metadata.get("synthetic",False) and digest_json(meta.get("teacher_identity"))!=digest_json(source_metadata.get("teacher_identity")): raise ValueError("Gallery teacher differs from training teacher")
    with np.load(path,allow_pickle=False) as f:
        ids=f["candidate_ids"].astype(str).tolist(); features=f["image_features"].astype(np.float32)
    if ids!=[r["candidate_id"] for r in expected]: raise ValueError("Protocol requires the fixed ordered 420-image gallery")
    if features.ndim!=2 or len(features)!=420 or not np.isfinite(features).all(): raise ValueError("Invalid candidate features")
    return features,ids


def validation_top1(model, predictions, candidate_features, candidate_ids, target_ids):
    if any(i not in candidate_ids for i in target_ids): raise ValueError("Validation query outside train+val gallery")
    candidates=model.candidate_embeddings(candidate_features,mode="visual")
    scores=F.normalize(predictions,dim=-1)@F.normalize(candidates,dim=-1).T
    targets=torch.tensor([candidate_ids.index(i) for i in target_ids],device=scores.device)
    return float((scores.argmax(dim=1)==targets).float().mean())


def _optimizer(model, config):
    opt = config["optimizer"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=opt["lr"], betas=tuple(opt["betas"]), weight_decay=opt["weight_decay"])
    epochs = config["training"]["epochs"]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs) if config["training"].get("scheduler") == "cosine" else torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.)
    return optimizer, scheduler


def _experiment_dir(output, resume):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    if resume and (Path(resume).resolve() != (output / "last.pt").resolve()):
        raise ValueError("Exact resume must use last.pt in the same run directory; use a new run for new experiments")
    if (output / "last.pt").exists() and not resume:
        raise FileExistsError("Run already has a checkpoint: use --resume or a new output")
    return output


def train(config, bundle_path, output, subject, device="cpu", initialize=None, resume=None, stop_after=None):
    from .models import BraTop
    from .models import bra_top_loss
    from .models import transfer_encoder
    validate_config(config, "train")
    if initialize and resume:
        raise ValueError("--initialize and --resume are mutually exclusive")
    seed_everything(config["seed"])
    bundle = load_bundle(bundle_path); rows = bundle["rows"]; arrays = bundle["arrays"]
    if config.get("dataset") != bundle["metadata"]["dataset"]:
        raise ValueError("Config dataset differs from bundle dataset")
    if bool(config.get("synthetic", False)) != bool(bundle["metadata"].get("synthetic", False)):
        raise ValueError("Config and bundle synthetic flags differ")
    protocol=config.get("protocol_id")=="tod_reanalysis_2026"
    if config.get("protocol_id")!=bundle["metadata"].get("protocol_id"):
        raise ValueError("Config/bundle analysis protocol differs")
    indices = [i for i, r in enumerate(rows) if r["subject_id"] == str(subject) and r["split"] == "train"]
    if len(indices) < 2:
        raise ValueError("At least two independent training reference nodes required for this subject")
    # Reference order is fixed by manifest order and checkpointed. Never re-sort after training.
    ids = [rows[i]["sample_id"] for i in indices]
    if protocol:
        from .preprocessing import TrainStandardizer
        norm=TrainStandardizer(eps=0,drop_invalid=True).fit(arrays["fmri"][indices],ids,["train"]*len(ids)).state_dict()
    else: norm = _normalizer(arrays["fmri"][indices])
    norm["fit_sample_ids"] = ids
    x = torch.as_tensor(normalize(arrays["fmri"][indices], norm), device=device)
    iv = torch.as_tensor(arrays["image_features"][indices], dtype=torch.float32, device=device)
    st = torch.as_tensor(arrays["text_features"][indices], dtype=torch.float32, device=device)
    args = model_args(config, arrays, len(indices),num_voxels=x.shape[1]); model = BraTop(**args).to(device)
    protocol_state=None
    if protocol:
        from .data import validate_image_plan, candidate_inventory
        from .features import read_rows
        plan=validate_image_plan(read_rows(config["protocol"]["image_plan"]))
        by_image={r["stimulus_id"]:r for r in plan}
        for row in rows:
            if row["stimulus_id"] not in by_image or any(row[k]!=by_image[row["stimulus_id"]][k] for k in ("image_partition","category","structure","composition")):
                raise ValueError("Response image partition differs from authoritative protocol image plan")
        gallery,validation_ids=protocol_candidate_features(config["protocol"]["validation_candidates"],plan,"validation",bundle["metadata"])
        gallery=torch.as_tensor(gallery,device=device)
        from .provenance import sha256
        protocol_state={"protocol_id":"tod_reanalysis_2026","image_plan":plan,"validation_candidate_ids":validation_ids,"main_test_candidate_ids":[r["candidate_id"] for r in candidate_inventory(plan,"main_test")],"candidate_count":420,"reference_count_pre_qc":360,"reference_count_after_qc":len(indices),"qc_fit_sample_ids":ids,"voxel_indices":norm["retained_indices"],"validation_candidates_sha256":sha256(config["protocol"]["validation_candidates"]),"image_plan_sha256":sha256(config["protocol"]["image_plan"]),"original_run_ids":sorted({r["run_id"] for r in rows if r["subject_id"]==str(subject) and r["acquisition_phase"]=="original"})}
        if not any(r["subject_id"]==str(subject) and r["split"]=="val" for r in rows): raise ValueError("Protocol requires QC-passed validation queries for checkpoint selection")
    transfer = None
    if initialize:
        from .models import MaskedVoxelAutoencoder
        pretrained = load_checkpoint(initialize)
        if pretrained.get("stage") != "pretrain":
            raise ValueError("--initialize requires a MAE pretraining checkpoint")
        mae = MaskedVoxelAutoencoder(**pretrained["model_args"])
        mae.load_state_dict(pretrained["model"])
        transfer = transfer_encoder(mae.encoder, model.encoder)
    optimizer, scheduler = _optimizer(model, config)
    output = _experiment_dir(output, resume)
    start = 0; history = []; best_validation = None
    config_hash = digest_json(config)
    if resume:
        ck = load_checkpoint(resume, device)
        for key, expected in (("stage", "train"), ("config_hash", config_hash), ("data_hash", bundle["fingerprint"]), ("reference_ids", ids), ("subject", str(subject))):
            if ck[key] != expected:
                raise ValueError(f"Resume mismatch: {key}")
        if digest_json(ck.get("protocol_evaluation"))!=digest_json(protocol_state): raise ValueError("Resume protocol plan/gallery identity mismatch")
        model.load_state_dict(ck["model"]); optimizer.load_state_dict(ck["optimizer"]); scheduler.load_state_dict(ck["scheduler"])
        start = ck["next_epoch"]; history = ck["history"]; best_validation = ck.get("best_validation"); restore_rng(ck["rng"])
    write_json(output / "resolved_config.json", config)
    write_json(output / "provenance.json", {"stage": "train", "subject": subject, "data_hash": bundle["fingerprint"], "reference_ids": ids, "reference_order_hash": digest_json(ids), "voxel_order": bundle["metadata"]["voxel_order"], "source_metadata": bundle["metadata"], "initialize": str(initialize) if initialize else None, "transfer": transfer, "device": device, "torch": torch.__version__})
    batch_size = config["training"]["batch_size"]; epochs = config["training"]["epochs"]
    end = min(epochs, start + stop_after) if stop_after else epochs
    for epoch in range(start, end):
        begin = time.perf_counter(); model.train(); totals = {}
        order = torch.randperm(len(indices), device=device)
        for offset in range(0, len(indices), batch_size):
            take = order[offset:offset + batch_size]
            optimizer.zero_grad(set_to_none=True)
            prediction = model(x[take], x)
            losses = bra_top_loss(model, prediction, iv[take], st[take], iv, st, config["loss"])
            loss = losses["total"]
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss")
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), config["training"]["grad_clip"], error_if_nonfinite=True)
            optimizer.step()
            for k, value in losses.items():
                if torch.is_tensor(value) and value.numel() == 1:
                    totals[k] = totals.get(k, 0.) + float(value.detach()) * len(take) / len(indices)
        scheduler.step()
        record = {"epoch": epoch + 1, "seconds": time.perf_counter() - begin, "lr": optimizer.param_groups[0]["lr"], **totals}
        model.eval()
        with torch.no_grad():
            reference = model.build_reference(x)
            validation = [i for i, r in enumerate(rows) if r["subject_id"] == str(subject) and r["split"] == "val"]
            improved = False
            if validation:
                vx = torch.as_tensor(normalize(arrays["fmri"][validation], norm), device=device)
                vh = model.predict(vx, reference)
                if protocol:
                    score=validation_top1(model,vh,gallery,validation_ids,[rows[i]["stimulus_id"] for i in validation])
                    record["val_top1"]=score; record["val_candidates"]=420; record["val_queries_after_qc"]=len(validation)
                else:
                    vv, vs = model.map_targets(torch.as_tensor(arrays["image_features"][validation], dtype=torch.float32, device=device), torch.as_tensor(arrays["text_features"][validation], dtype=torch.float32, device=device))
                    score=float((F.cosine_similarity(vh,vv)+F.cosine_similarity(vh,vs)).mean()/2); record["val_target_cosine"]=score
                improved = best_validation is None or score > best_validation
                if improved: best_validation = score
        history.append(record)
        with (output / "metrics.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        checkpoint = {"format_version": 1, "stage": "train", "subject": str(subject), "model_args": args, "model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "rng": rng_state(), "next_epoch": epoch + 1, "history": history, "config": config, "config_hash": config_hash, "data_hash": bundle["fingerprint"], "normalizer": norm, "voxel_order": bundle["metadata"]["voxel_order"], "reference_ids": ids, "reference_order_hash": digest_json(ids), "reference_fmri": x, "reference": reference, "reference_hash": tensor_digest(reference), "source_metadata": bundle["metadata"]}
        checkpoint["best_validation"] = best_validation
        checkpoint["selection"] = "validation_top1_420_earlier_tie" if protocol else "validation_mean_target_cosine" if validation else "fixed_epoch_no_validation"
        if protocol_state: checkpoint["protocol_evaluation"]=protocol_state
        save_checkpoint(output / "last.pt", checkpoint)
        if improved: save_checkpoint(output / "best.pt", checkpoint)
    selected = output / "best.pt" if best_validation is not None else output / "last.pt"
    if not selected.exists(): raise ValueError("Selected checkpoint missing; restore best.pt in this run directory")
    return {"checkpoint": str(selected), "resume_checkpoint": str(output / "last.pt"), "selection": "validation_top1_420_earlier_tie" if protocol else "validation_mean_target_cosine" if best_validation is not None else "fixed_epoch_no_validation", "epochs_completed": end, "reference_nodes": len(ids), "subject": str(subject), "synthetic": bundle["metadata"].get("synthetic", False), "history": history}


def pretrain(config, data_path, output, device="cpu", resume=None, stop_after=None, manifest=None, metadata=None):
    from .models import MaskedVoxelAutoencoder
    validate_config(config, "pretrain"); seed_everything(config["seed"])
    from .provenance import sha256
    with np.load(data_path, allow_pickle=False) as f:
        values = f["fmri"].astype(np.float32)
        ids = f["sample_ids"].astype(str).tolist()
        splits = f["splits"].astype(str)
    if values.ndim != 2 or not np.isfinite(values).all() or len(ids) != len(values) or len(set(ids)) != len(ids) or len(splits) != len(ids):
        raise ValueError("MAE input requires finite fmri, unique sample_ids and splits")
    source = {"synthetic": config.get("synthetic", False)}
    if not config.get("synthetic", False):
        if config.get("dataset") != "hcp": raise ValueError("Real resting-state pretraining config must specify dataset=hcp")
        from .data import load_manifest, validate_manifest
        if not manifest or not metadata:
            raise ValueError("Real HCP pretraining requires --manifest and --metadata (run/subject IDs, ROI voxel order, provenance)")
        rows = load_manifest(manifest); validate_manifest(rows, dataset="hcp")
        if [r["sample_id"] for r in rows] != ids or [r["split"] for r in rows] != splits.tolist():
            raise ValueError("HCP manifest and NPZ sample order/splits differ")
        source = json.loads(Path(metadata).read_text(encoding="utf-8"))
        if not source.get("voxel_order") or not source.get("provenance"):
            raise ValueError("HCP metadata requires voxel_order and provenance")
    take = np.flatnonzero(splits == "train")
    if len(take) < 2:
        raise ValueError("MAE requires training samples")
    norm = _normalizer(values[take]); norm["fit_sample_ids"] = [ids[i] for i in take]
    x = torch.as_tensor(normalize(values[take], norm), device=device)
    args = {"num_voxels": values.shape[1], "encoder_config": config["encoder"], **config["mae"]}
    model = MaskedVoxelAutoencoder(**args).to(device); optimizer, scheduler = _optimizer(model, config)
    start = 0; history = []; config_hash = digest_json(config); data_hash = digest_json({"arrays": sha256(data_path), "manifest": sha256(manifest) if manifest else None, "metadata": sha256(metadata) if metadata else None})
    if resume:
        ck = load_checkpoint(resume, device)
        if ck["stage"] != "pretrain" or ck["config_hash"] != config_hash or ck["data_hash"] != data_hash:
            raise ValueError("Pretraining resume stage/config/data mismatch")
        model.load_state_dict(ck["model"]); optimizer.load_state_dict(ck["optimizer"]); scheduler.load_state_dict(ck["scheduler"])
        start = ck["next_epoch"]; history = ck["history"]; restore_rng(ck["rng"])
    output = _experiment_dir(output, resume)
    write_json(output / "resolved_config.json", config)
    epochs = config["training"]["epochs"]; end = min(epochs, start + stop_after) if stop_after else epochs
    for epoch in range(start, end):
        begin = time.perf_counter(); model.train(); total = 0.
        for take in torch.randperm(len(x), device=device).split(config["training"]["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            loss = model(x[take])["loss"]
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite MAE loss")
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), config["training"]["grad_clip"], error_if_nonfinite=True); optimizer.step()
            total += float(loss.detach()) * len(take) / len(x)
        scheduler.step(); history.append({"epoch": epoch + 1, "masked_mse": total, "seconds": time.perf_counter() - begin})
        save_checkpoint(output / "last.pt", {"format_version": 1, "stage": "pretrain", "model_args": args, "model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "rng": rng_state(), "next_epoch": epoch + 1, "history": history, "config": config, "config_hash": config_hash, "data_hash": data_hash, "normalizer": norm, "source_metadata": source})
    write_json(output / "history.json", history)
    return {"checkpoint": str(output / "last.pt"), "epochs_completed": end, "history": history}


def export_reference(checkpoint, output):
    ck = load_checkpoint(checkpoint)
    if ck.get("stage") != "train":
        raise ValueError("Requires downstream checkpoint")
    if digest_json(ck["reference_ids"]) != ck["reference_order_hash"] or tensor_digest(ck["reference"]) != ck["reference_hash"]:
        raise ValueError("Corrupt reference identity or content")
    fields = ("format_version", "stage", "subject", "model_args", "model", "normalizer", "voxel_order", "reference_ids", "reference_order_hash", "reference", "reference_hash", "config", "config_hash", "data_hash", "source_metadata", "selection", "best_validation", "next_epoch")
    exported={k:ck[k] for k in fields}
    if ck.get("protocol_evaluation"): exported["protocol_evaluation"]=ck["protocol_evaluation"]
    save_checkpoint(output,exported)
    return {"output": str(output), "reference_nodes": len(ck["reference_ids"]), "reference_hash": ck["reference_hash"]}


@torch.no_grad()
def infer(checkpoint, query_path, candidates_path, output, mode="visual", device="cpu", batch_size=64):
    from .models import BraTop
    output = Path(output)
    if output.suffix != ".npz": raise ValueError("Inference output must end in .npz")
    if batch_size < 1: raise ValueError("batch_size must be positive")
    ck = load_checkpoint(checkpoint, device)
    if ck["stage"] != "train" or digest_json(ck["reference_ids"]) != ck["reference_order_hash"]:
        raise ValueError("Invalid reference export")
    model = BraTop(**ck["model_args"]).to(device); model.load_state_dict(ck["model"]); model.eval()
    query = load_bundle(query_path, require_targets=False, validate=False)
    if query["metadata"]["voxel_order"] != ck["voxel_order"]:
        raise ValueError("Query voxel ordering differs from checkpoint")
    if any(r["subject_id"] != ck["subject"] for r in query["rows"]):
        raise ValueError("Query subject differs from subject-specific model")
    protocol_state=ck.get("protocol_evaluation")
    if protocol_state:
        from .data import validate_protocol_manifest
        if mode!="visual": raise ValueError("This 420-composition protocol uses visual candidate matching")
        validate_protocol_manifest(query["rows"])
        if any(r["acquisition_phase"]!="independent_test" or r["split"] not in {"seen_test","unseen_test"} for r in query["rows"]): raise ValueError("Main inference cannot include original auxiliary unseen responses")
        if any(r["run_id"] in protocol_state["original_run_ids"] for r in query["rows"]): raise ValueError("Main test run overlaps checkpoint original run identities")
        protocol_candidate_features(candidates_path,protocol_state["image_plan"],"main_test",ck["source_metadata"])
        plan_by_id={r["stimulus_id"]:r for r in protocol_state["image_plan"]}
        for r in query["rows"]:
            p=plan_by_id[r["stimulus_id"]]
            if p["image_partition"]!=r["image_partition"] or (r["split"]=="seen_test" and p["selected_seen_test"]!="true"): raise ValueError("Main query violates fixed image allocation")
    if not ck["source_metadata"].get("synthetic", False):
        from .features import validate_teacher_identity
        from .provenance import sha256
        meta = json.loads(Path(candidates_path).with_suffix(".json").read_text(encoding="utf-8"))
        validate_teacher_identity(meta.get("teacher_identity"))
        if meta.get("npz_sha256") != sha256(candidates_path): raise ValueError("Candidate cache checksum mismatch")
        if digest_json(meta["teacher_identity"]) != digest_json(ck["source_metadata"]["teacher_identity"]):
            raise ValueError("Candidate teacher identity differs from training features")
    with np.load(candidates_path, allow_pickle=False) as f:
        key = "image_features" if mode == "visual" else "text_features"
        features = torch.as_tensor(f[key], dtype=torch.float32, device=device)
        candidate_ids = f["candidate_ids"].astype(str)
    if len(candidate_ids) != len(features) or len(set(candidate_ids.tolist())) != len(candidate_ids):
        raise ValueError("Candidate IDs must be unique and aligned")
    if features.ndim != 2 or not torch.isfinite(features).all():
        raise ValueError("Non-finite/malformed candidates")
    candidates = F.normalize(model.candidate_embeddings(features, mode=mode), dim=-1)
    state = ck["reference"]; before = tensor_digest(state)
    if before != ck["reference_hash"]:
        raise ValueError("Reference content checksum mismatch")
    x = normalize(query["arrays"]["fmri"], ck["normalizer"])
    embeddings = []
    for start in range(0, len(x), batch_size):
        embeddings.append(model.predict(torch.as_tensor(x[start:start + batch_size], device=device), state).cpu())
    h = torch.cat(embeddings); scores = F.normalize(h, dim=-1) @ candidates.cpu().T
    if tensor_digest(state) != before:
        raise RuntimeError("Inference modified frozen reference")
    output = Path(output); output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, scores=scores.numpy(), embeddings=h.numpy(), sample_ids=query["arrays"]["sample_ids"], candidate_ids=candidate_ids)
    from .provenance import sha256
    report={"checkpoint_sha256":sha256(checkpoint),"candidate_sha256":sha256(candidates_path),"query_hash":query["fingerprint"],"reference_hash":before,"mode":mode,"subject":ck["subject"],"label_input":False}
    if protocol_state:
        from collections import Counter
        report.update(protocol_id="tod_reanalysis_2026",evaluation_phase="main_test",candidate_count=420,query_counts_after_qc=dict(Counter(r["split"] for r in query["rows"])),repeat_averaging=False)
    write_json(output.with_suffix(".json"),report)
    return {"output": str(output), "queries": len(x), "candidates": len(candidate_ids), "reference_unchanged": True}
