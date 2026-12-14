"""ROI extraction, trial-wise GLMs, and training-set standardization."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np


class TrainStandardizer:
    """Voxel-wise z-score fitted solely to samples labelled train."""
    def __init__(self, eps=1e-8, drop_invalid=False):
        self.eps = float(eps)
        self.drop_invalid = bool(drop_invalid)
        if self.eps < 0: raise ValueError("eps must be nonnegative")

    def fit(self, x, sample_ids, splits):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or len(x) != len(sample_ids) or len(x) != len(splits) or (not self.drop_invalid and not np.isfinite(x).all()):
            raise ValueError("Expected finite [samples, voxels] and aligned IDs/splits")
        keep = np.asarray(splits) == "train"
        if not keep.any(): raise ValueError("No training samples for normalization")
        ids = np.asarray(sample_ids).astype(str)
        if len(set(ids)) != len(ids): raise ValueError("Duplicate sample IDs")
        self.input_width_ = x.shape[1]
        finite=np.isfinite(x[keep]).all(axis=0)
        eligible=np.flatnonzero(finite)
        if self.drop_invalid:
            std_valid=x[keep][:,eligible].std(axis=0,ddof=0)
            self.retained_indices_=eligible[std_valid>self.eps]
            if not len(self.retained_indices_): raise ValueError("No valid nonconstant training voxels remain")
        else: self.retained_indices_=np.arange(x.shape[1])
        self.invalid_voxels_=np.flatnonzero(~finite)
        selected=x[keep][:,self.retained_indices_]
        self.mean_ = selected.mean(axis=0)
        std = selected.std(axis=0, ddof=0)
        self.scale_ = np.where(std > self.eps, std, 1.0)
        self.constant_voxels_ = eligible[std_valid<=self.eps] if self.drop_invalid else np.flatnonzero(std<=self.eps)
        self.fit_ids_ = ids[keep].tolist()
        self.fit_fingerprint_ = hashlib.sha256(json.dumps(self.fit_ids_).encode()).hexdigest()
        return self

    def transform(self, x):
        if not hasattr(self, "mean_"): raise ValueError("Standardizer has not been fitted")
        x = np.asarray(x)
        if x.ndim != 2 or x.shape[1] != self.input_width_:
            raise ValueError("Invalid transform shape/values")
        x=x[:,self.retained_indices_]
        if not np.isfinite(x).all(): raise ValueError("Invalid values on training-retained voxels; do not refit selection on validation/test")
        return ((x - self.mean_) / self.scale_).astype(np.float32)

    def save(self, path):
        if not hasattr(self, "mean_"): raise ValueError("Standardizer has not been fitted")
        np.savez(path, mean=self.mean_, scale=self.scale_, fit_ids=np.asarray(self.fit_ids_),
                 constant_voxels=self.constant_voxels_, eps=np.asarray(self.eps),
                 fit_fingerprint=np.asarray(self.fit_fingerprint_),input_width=self.input_width_,retained_indices=self.retained_indices_,invalid_voxels=self.invalid_voxels_,drop_invalid=self.drop_invalid)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            obj = cls(float(data["eps"]),bool(data["drop_invalid"]) if "drop_invalid" in data else False)
            obj.mean_ = data["mean"].copy(); obj.scale_ = data["scale"].copy()
            obj.fit_ids_ = data["fit_ids"].astype(str).tolist()
            obj.constant_voxels_ = data["constant_voxels"].copy()
            obj.fit_fingerprint_ = str(data["fit_fingerprint"])
            obj.input_width_=int(data["input_width"]) if "input_width" in data else len(obj.mean_)
            obj.retained_indices_=data["retained_indices"].copy() if "retained_indices" in data else np.arange(len(obj.mean_))
            obj.invalid_voxels_=data["invalid_voxels"].copy() if "invalid_voxels" in data else np.array([],dtype=int)
        return obj

    def state_dict(self):
        return dict(mean=self.mean_,scale=self.scale_,fit_sample_ids=self.fit_ids_,fit_fingerprint=self.fit_fingerprint_,input_width=self.input_width_,retained_indices=self.retained_indices_,invalid_voxels=self.invalid_voxels_,constant_voxels=self.constant_voxels_,eps=self.eps,drop_invalid=self.drop_invalid)

    @classmethod
    def from_state_dict(cls,state):
        obj=cls(state.get("eps",1e-8),state.get("drop_invalid",False))
        obj.mean_=np.asarray(state["mean"]); obj.scale_=np.asarray(state["scale"])
        obj.input_width_=int(state.get("input_width",len(obj.mean_))); obj.retained_indices_=np.asarray(state.get("retained_indices",np.arange(len(obj.mean_))),dtype=int)
        obj.fit_ids_=list(state.get("fit_sample_ids",[])); obj.fit_fingerprint_=state.get("fit_fingerprint","")
        obj.invalid_voxels_=np.asarray(state.get("invalid_voxels",[]),dtype=int); obj.constant_voxels_=np.asarray(state.get("constant_voxels",[]),dtype=int)
        return obj


def discard_initial_volumes(signal, events, *, n_discard, tr, onset_origin="original_scan"):
    """Trim a [time, voxel] series and convert event onsets to retained-scan time."""
    y = np.asarray(signal)
    if y.ndim != 2 or not isinstance(n_discard, int) or not 0 <= n_discard < len(y) or tr <= 0:
        raise ValueError("Invalid time series, discard count or TR")
    onset_origin={"original_scan_zero":"original_scan","retained_scan_zero":"retained_scan"}.get(onset_origin,onset_origin)
    if onset_origin not in {"original_scan","retained_scan"}: raise ValueError("Explicit onset origin must be original_scan or retained_scan")
    adjusted = []
    for event in events:
        e = dict(event); e["onset"] = float(e["onset"]) - (n_discard * tr if onset_origin=="original_scan" else 0)
        if "onset_seconds" in e:
            e["onset_recorded_seconds"]=e["onset_seconds"];e["onset_seconds"]=e["onset"]
            e["onset_reference_after_conversion"]="retained_scan"
        if e["onset"] < 0:
            raise ValueError("Event starts in discarded scans; explicitly resolve before response estimation")
        adjusted.append(e)
    return y[n_discard:].copy(), adjusted, np.arange(n_discard, len(y), dtype=np.int64)


def extract_roi(nifti_path, mask_path, *, expected_voxel_indices=None, affine_atol=1e-5, allow_nonfinite=False):
    """Extract C-order voxel indices from an ROI on the same spatial grid."""
    import nibabel as nib
    img = nib.load(str(nifti_path)); mask_img = nib.load(str(mask_path))
    if len(img.shape) not in (3, 4) or mask_img.shape != img.shape[:3]:
        raise ValueError("ROI and functional spatial grids differ")
    if not np.allclose(img.affine, mask_img.affine, atol=affine_atol, rtol=0):
        raise ValueError("ROI/functional affines differ; explicit spatial registration is required")
    mask = mask_img.get_fdata()
    if not np.isfinite(mask).all(): raise ValueError("Nonfinite ROI mask")
    indices = np.flatnonzero(mask.reshape(-1, order="C") > 0)
    if not len(indices): raise ValueError("Empty ROI mask")
    if expected_voxel_indices is not None and not np.array_equal(indices, expected_voxel_indices):
        raise ValueError("Voxel ordering differs from training reference")
    values = img.get_fdata(dtype=np.float32)
    if values.ndim == 3: values = values[..., None]
    out = values.reshape((-1, values.shape[-1]), order="C")[indices].T
    if not allow_nonfinite and not np.isfinite(out).all(): raise ValueError("Nonfinite ROI response values")
    provenance = {"nifti": str(Path(nifti_path).resolve()), "mask": str(Path(mask_path).resolve()),
                  "spatial_shape": list(img.shape[:3]), "affine": img.affine.tolist(),
                  "order": "C_xyz_flat", "voxel_indices": indices.tolist(),
                  "voxel_order_sha256": hashlib.sha256(indices.astype("<i8").tobytes()).hexdigest()}
    return out, provenance


def spm_canonical_hrf(dt, duration=32.0):
    """Double-gamma HRF (shape 6/16, undershoot 1/6); no derivative basis."""
    from scipy.stats import gamma
    if dt <= 0: raise ValueError("dt must be positive")
    t = np.arange(0, duration, dt)
    h = gamma.pdf(t, 6) - gamma.pdf(t, 16) / 6.0
    return h / h.sum()


def motion_nuisance(parameters):
    """Per retained run: SPM translations mm, rotations radians; no censor deletion."""
    p=np.asarray(parameters,dtype=float)
    if p.ndim!=2 or p.shape[1]!=6 or len(p)<2 or not np.isfinite(p).all(): raise ValueError("Motion must be finite [retained_scans,6]")
    diff=np.vstack([np.zeros((1,6)),np.diff(p,axis=0)])
    first12=np.column_stack([p,diff]); motion24=np.column_stack([first12,first12**2])
    fd=np.abs(diff[:,:3]).sum(axis=1)+50*np.abs(diff[:,3:]).sum(axis=1)
    flagged=fd>.5; spikes=np.eye(len(p))[:,flagged]
    mean=float(fd.mean()); fraction=float(flagged.mean())
    return {"motion24":motion24,"fd":fd,"spikes":spikes,"flagged":flagged,"mean_fd":mean,"flagged_fraction":fraction,"exclude_run":bool(mean>.3 or fraction>.2),"radius_mm":50.,"thresholds":{"volume_fd_gt":.5,"mean_fd_gt":.3,"fraction_gt":.2},"neighbor_expansion":0}


def nuisance_matrix(motion,wm,csf):
    qc=motion_nuisance(motion); columns=[]
    for name,signal in (("wm",wm),("csf",csf)):
        signal=np.asarray(signal,dtype=float).reshape(-1)
        if signal.shape!=(len(motion),) or not np.isfinite(signal).all(): raise ValueError(f"{name} must align to retained scans")
        columns.append(signal)
    matrix=np.column_stack([qc["motion24"],*columns,qc["spikes"]])
    names=[f"motion_{i}" for i in range(6)]+[f"motion_diff_{i}" for i in range(6)]+[f"motion12_square_{i}" for i in range(12)]+["wm_gt_0.95","csf_gt_0.95"]+[f"spike_{i}" for i in np.flatnonzero(qc["flagged"])]
    return matrix,names,qc


def tissue_mean_signal(nifti_path,probability_path,threshold=.95):
    """Pre-resampled probability map; enforce same grid, threshold strictly >.95."""
    import nibabel as nib
    img=nib.load(str(nifti_path)); prob=nib.load(str(probability_path))
    if len(img.shape)!=4 or prob.shape!=img.shape[:3] or not np.allclose(img.affine,prob.affine,atol=1e-5,rtol=0): raise ValueError("Tissue map must be linearly resampled to the functional grid first")
    data=img.get_fdata(dtype=np.float32); mask=prob.get_fdata()>threshold
    if not mask.any(): raise ValueError("Empty tissue probability mask")
    signal=data[mask].mean(axis=0)
    if not np.isfinite(signal).all(): raise ValueError("Nonfinite tissue mean")
    return signal


def trial_design(n_scans, events, *, tr, oversampling=16, highpass_seconds=None, nuisance=None, microtime_onset=1):
    """Build LSA design with one canonical-HRF regressor per event and run intercept."""
    if n_scans < 2 or tr <= 0 or not isinstance(oversampling, int) or oversampling < 1:
        raise ValueError("Invalid scan/TR/oversampling")
    events = list(events)
    if not 1<=microtime_onset<=oversampling: raise ValueError("Invalid microtime onset")
    if not events: raise ValueError("No events supplied")
    trial_ids = [str(e["trial_id"]) for e in events]
    if len(set(trial_ids)) != len(trial_ids): raise ValueError("Duplicate trial_id within run")
    dt = tr / oversampling; fine_n = n_scans * oversampling
    hrf = spm_canonical_hrf(dt); columns = []
    for e in events:
        onset = float(e["onset"]); duration = float(e["duration"])
        if not np.isfinite([onset, duration]).all() or onset < 0 or duration < 0 or onset >= n_scans * tr:
            raise ValueError("Event onset/duration outside retained run")
        reg = np.zeros(fine_n)
        start = int(round(onset / dt)); stop = max(start + 1, int(round((onset + duration) / dt)))
        reg[start:min(stop, fine_n)] = 1
        columns.append(np.convolve(reg, hrf)[:fine_n][microtime_onset-1::oversampling])
    names = ["trial:" + x for x in trial_ids]
    if nuisance is not None:
        c = np.asarray(nuisance, dtype=float)
        if c.ndim != 2 or len(c) != n_scans or not np.isfinite(c).all():
            raise ValueError("Nuisance must be finite [retained scans, regressors]")
        columns.extend(c.T); names.extend(f"nuisance:{j}" for j in range(c.shape[1]))
    if highpass_seconds is not None:
        if highpass_seconds <= 0: raise ValueError("Highpass cutoff must be positive")
        n_dct = int(np.floor(2 * n_scans * tr / highpass_seconds))
        if n_dct >= n_scans: raise ValueError("Highpass cutoff removes the entire series")
        for k in range(1, n_dct + 1):
            columns.append(np.cos(np.pi * (np.arange(n_scans) + .5) * k / n_scans))
            names.append(f"dct:{k}")
    columns.append(np.ones(n_scans)); names.append("intercept")
    design = np.stack(columns, axis=1)
    return design, names


def estimate_trial_betas(signal, events, *, tr, nuisance=None, highpass_seconds=None,
                         ar1=0.0, oversampling=16, source_volume_indices=None, method="lsa",
                         microtime_onset=1, protocol_id=None, acquisition_phase=None):
    """Estimate LSA or LS-S trial responses with fixed AR(1) whitening.
    
    Each coefficient retains the contributing run-volume indices. The named TOD
    protocol permits image-level partitions within an acquisition phase while
    keeping original and independent-test runs separate. AR(1) is supplied by the
    caller rather than estimated by SPM ReML."""
    y = np.asarray(signal, dtype=np.float64); events = list(events)
    if y.ndim != 2 or not np.isfinite(y).all(): raise ValueError("Expected finite [time, voxel]")
    if not -1 < ar1 < 1: raise ValueError("AR(1) must lie in (-1, 1)")
    assignments = {e.get("split") for e in events}
    if protocol_id=="tod_reanalysis_2026":
        allowed={"original":{"train","val","aux_unseen_test"},"independent_test":{"seen_test","unseen_test"}}
        if acquisition_phase not in allowed or not assignments or not assignments<=allowed[acquisition_phase]: raise ValueError("Original and independent-test responses cannot share a GLM run")
        if method!="lss": raise ValueError("TOD reanalysis requires LS-S")
        if any(float(e["duration"])!=6 for e in events): raise ValueError("Protocol stimulus duration is 6 seconds")
    elif None in assignments or "" in assignments or len(assignments) != 1:
        raise ValueError("All trials in a jointly fitted run need one explicit split; do not mix train/test volumes")
    if method not in {"lsa","lss"}: raise ValueError("method must be lsa or lss")
    x, names = trial_design(len(y), events, tr=tr, nuisance=nuisance,
                           highpass_seconds=highpass_seconds, oversampling=oversampling,microtime_onset=microtime_onset)
    def fit(design):
        xw=design.copy(); yw=y.copy()
        if ar1:
            xw[1:]=design[1:]-ar1*design[:-1]; yw[1:]=y[1:]-ar1*y[:-1]
            xw[0]*=np.sqrt(1-ar1**2); yw[0]*=np.sqrt(1-ar1**2)
        rank=int(np.linalg.matrix_rank(xw))
        if rank<xw.shape[1] or xw.shape[0]<=xw.shape[1]: raise ValueError("Trial design is rank deficient or has no residual degrees of freedom")
        return np.linalg.lstsq(xw,yw,rcond=None)[0],rank
    if method=="lss":
        if len(events)<2: raise ValueError("LS-S requires target and at least one other trial")
        task=x[:,:len(events)]; extra=x[:,len(events):]; coefs=[]; ranks=[]
        for i in range(len(events)):
            design=np.column_stack([task[:,i],task.sum(axis=1)-task[:,i],extra])
            fitted,rank=fit(design); coefs.append(fitted[0]); ranks.append(rank)
        coef=np.asarray(coefs); rank=ranks
    else: coef,rank=fit(x)
    volumes = np.arange(len(y)) if source_volume_indices is None else np.asarray(source_volume_indices)
    if volumes.shape != (len(y),) or len(set(volumes.tolist())) != len(y):
        raise ValueError("source_volume_indices must identify every retained volume uniquely")
    provenance = {"implementation": f"python_{method.upper()}_fixed_AR1_not_SPM_ReML", "tr": tr,
                  "hrf": "double_gamma_6_16_ratio_6", "hrf_support_seconds": 32,
                  "oversampling": oversampling, "highpass_seconds": highpass_seconds,
                  "ar1": ar1, "regressor_names": names, "rank": rank,
                  "source_volumes": volumes.astype(int).tolist(), "split": next(iter(assignments)) if len(assignments)==1 else None,
                  "response_partitions":sorted(assignments),"method":method,"microtime_onset":microtime_onset,"protocol_id":protocol_id,"acquisition_phase":acquisition_phase}
    return coef[:len(events)].astype(np.float32), provenance


def average_repetitions(features, rows, *, expected_count=None):
    """Average only within subject, stimulus AND split; retain acquisition provenance."""
    from collections import defaultdict
    x = np.asarray(features); rows = list(rows)
    if x.ndim != 2 or len(x) != len(rows) or not np.isfinite(x).all():
        raise ValueError("Features/manifest mismatch")
    groups = defaultdict(list)
    for i, r in enumerate(rows): groups[(r["subject_id"], r["stimulus_id"], r["split"])].append(i)
    means = []; output = []
    for key, indices in sorted(groups.items()):
        if expected_count is not None and len(indices) != expected_count:
            raise ValueError(f"Expected {expected_count} repetitions for {key}; found {len(indices)}")
        acquisition_keys = {(rows[i]["run_id"], rows[i]["acquisition_id"]) for i in indices}
        if len(acquisition_keys) != len(indices):
            raise ValueError("Derived responses from one acquisition cannot be counted as independent repeats")
        means.append(x[indices].mean(axis=0))
        r = dict(rows[indices[0]])
        r.update(sample_id="avg::" + "::".join(key), n_repetitions=str(len(indices)),
                 source_sample_ids=json.dumps([rows[i]["sample_id"] for i in indices]),
                 source_acquisitions=json.dumps(sorted(acquisition_keys)))
        r.update(run_id="__pooled__", trial_id=r["sample_id"], acquisition_id=r["sample_id"])
        volume_records = []
        for i in indices:
            value = rows[i].get("source_volumes")
            if value:
                volume_records.append({"run_id": rows[i]["run_id"],
                                       "source_volumes": json.loads(value) if isinstance(value, str) else value})
        r.pop("source_volumes", None)
        if volume_records: r["source_volume_records"] = json.dumps(volume_records)
        output.append(r)
    return np.asarray(means, dtype=np.float32), output
