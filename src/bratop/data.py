"""Dataset records, image partitions, and acquisition protocols."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .preprocessing import TrainStandardizer
from .provenance import digest_json

__all__ = ['load_manifest', 'save_manifest', 'validate_manifest', 'audit_manifest', 'import_author_split', 'build_proposed_tod_split', 'TrainStandardizer']


# TOD acquisition protocol

PROTOCOL_ID = "tod_reanalysis_2026"
ALIASES = {"participant_id":"subject_id", "image_id":"stimulus_id", "category_id":"category", "structure_id":"structure", "task_type":"task", "response_partition":"split", "onset_seconds":"onset", "duration_seconds":"duration"}
EXPECTED = {"train":360,"val":60,"aux_unseen_test":60,"seen_test":60,"unseen_test":60}


def canonical_rows(rows):
    result=[]
    for source in rows:
        r=dict(source)
        for external,internal in ALIASES.items():
            if r.get(external) and r.get(internal) and str(r[external]) != str(r[internal]):
                raise ValueError(f"Conflicting manifest aliases: {external}/{internal}")
            if r.get(external): r[internal]=str(r[external])
        for k in ("subject_id","run_id","trial_id","stimulus_id","category","structure","split"):
            if k in r: r[k]=str(r[k])
        if r.get("category") and r.get("structure"):
            r.setdefault("composition",r["category"]+"::"+r["structure"])
        if all(r.get(k) for k in ("subject_id","run_id","trial_id")):
            r.setdefault("sample_id","::".join(r[k] for k in ("subject_id","run_id","trial_id")))
            r.setdefault("acquisition_id",r["trial_id"])
        for external,internal in ALIASES.items():
            if r.get(internal) is not None: r[external]=r[internal]
        result.append(r)
    return result


def create_image_plan(inventory, seed=2026):
    rows=canonical_rows(inventory)
    if seed != 2026: raise ValueError("This named protocol fixes split_seed=2026")
    if len(rows)!=480 or len({r["stimulus_id"] for r in rows})!=480:
        raise ValueError("Image inventory must contain exactly 480 unique actual image IDs")
    categories=sorted({r["category"] for r in rows}); structures=sorted({r["structure"] for r in rows})
    cells={(r["category"],r["structure"]) for r in rows}
    if len(categories)!=60 or len(structures)!=8 or len(cells)!=480:
        raise ValueError("Inventory must contain the full 60 x 8 category-structure grid")
    rng=np.random.Generator(np.random.PCG64(seed))
    categories=list(rng.permutation(categories)); structures=list(rng.permutation(structures))
    ci={str(x):i for i,x in enumerate(categories)}; si={str(x):i for i,x in enumerate(structures)}
    plan=[]
    for r in sorted(rows,key=lambda r:r["stimulus_id"]):
        c=ci[r["category"]]; j=si[r["structure"]]
        part="val" if j==c%8 else "unseen_test" if j==(c+4)%8 else "train"
        selected=j==(c+2)%8
        plan.append({"image_id":r["stimulus_id"],"stimulus_id":r["stimulus_id"],"category_id":r["category"],"category":r["category"],"structure_id":r["structure"],"structure":r["structure"],"composition":r["category"]+"::"+r["structure"],"image_partition":part,"selected_seen_test":str(selected).lower(),"protocol_id":PROTOCOL_ID,"split_seed":seed,"record_type":"image_allocation_plan"})
    counts=Counter(r["image_partition"] for r in plan)
    if counts!={"train":360,"val":60,"unseen_test":60}: raise AssertionError(counts)
    per_structure={s:dict(Counter(r["image_partition"] for r in plan if r["structure"]==s)) for s in structures}
    if any(v["train"]!=45 or v["val"]+v["unseen_test"]!=15 or v["val"] not in (7,8) for v in per_structure.values()): raise AssertionError(per_structure)
    report={"protocol_id":PROTOCOL_ID,"status":"planned_not_acquired","seed":seed,"rng":"numpy.Generator(PCG64)","numpy_version":np.__version__,"category_permutation":categories,"structure_permutation":structures,"counts":dict(counts),"seen_test_selected":60,"per_structure":per_structure,"image_plan_hash":digest_json(plan)}
    return plan,report


def validate_image_plan(plan):
    expected,_=create_image_plan(plan)
    by_id={r["stimulus_id"]:r for r in canonical_rows(plan)}
    for r in expected:
        actual=by_id[r["stimulus_id"]]
        for key in ("image_partition","selected_seen_test"):
            if str(actual.get(key,"")).lower()!=str(r[key]).lower(): raise ValueError(f"Image plan differs from fixed seed/formula: {r['stimulus_id']} {key}")
    return expected


def create_test_schedule(image_rows, seed=2026):
    plan=validate_image_plan(image_rows)
    selected=[r for r in plan if r["image_partition"]=="unseen_test" or r["selected_seen_test"]=="true"]
    order=np.random.Generator(np.random.PCG64(seed)).permutation(len(selected))
    return [{**selected[int(j)],"planned_trial_index":i+1,"response_partition":"seen_test" if selected[int(j)]["image_partition"]=="train" else "unseen_test","acquisition_phase":"independent_test","qc_status":"pending","acquisition_status":"planned","planned_onset_seconds":62+10*i,"duration_seconds":6,"record_type":"acquisition_schedule_not_observed_events"} for i,j in enumerate(order)]


def candidate_inventory(plan, phase):
    plan=validate_image_plan(plan)
    if phase not in {"validation","main_test"}: raise ValueError("phase must be validation or main_test")
    held="val" if phase=="validation" else "unseen_test"
    chosen=[r for r in plan if r["image_partition"] in {"train",held}]
    return [dict(candidate_id=r["stimulus_id"],stimulus_id=r["stimulus_id"],image_id=r["stimulus_id"],composition=r["composition"],image_partition=r["image_partition"],seen=str(r["image_partition"]=="train").lower(),protocol_id=PROTOCOL_ID,evaluation_phase=phase) for r in chosen]


def assign_responses(acquisitions, plan):
    images={r["stimulus_id"]:r for r in validate_image_plan(plan)}
    rows=canonical_rows(acquisitions); output=[]
    for r in rows:
        image=images[r["stimulus_id"]]; phase=r.get("acquisition_phase")
        if any(r.get(k) and r[k]!=image[k] for k in ("category","structure")): raise ValueError("Acquisition labels conflict with image inventory")
        if phase not in {"original","independent_test"}: raise ValueError("Actual acquisition_phase must be explicitly recorded")
        if r.get("task")!="single": raise ValueError("Paired responses cannot enter single-object decoding")
        if phase=="original": split="aux_unseen_test" if image["image_partition"]=="unseen_test" else image["image_partition"]
        else:
            if image["image_partition"]=="unseen_test": split="unseen_test"
            elif image["selected_seen_test"]=="true": split="seen_test"
            else: raise ValueError("Independent run contains an image outside its fixed 60+60 selection")
        if r.get("split") and r["split"]!=split: raise ValueError("Recorded response split conflicts with image plan and phase")
        if r.get("qc_status") not in {"pass","excluded","pending"}: raise ValueError("Actual QC status must be explicit")
        r.update(protocol_id=PROTOCOL_ID,image_partition=image["image_partition"],split=split,response_partition=split,category=image["category"],category_id=image["category"],structure=image["structure"],structure_id=image["structure"],composition=image["composition"],selected_seen_test=image["selected_seen_test"])
        output.append(r)
    validate_protocol_manifest(output)
    return output


def _array(value):
    return json.loads(value) if isinstance(value,str) and value else value or []


def validate_protocol_manifest(rows, require_seen=False):
    rows=canonical_rows(rows)
    if not rows: raise ValueError("Protocol manifest is empty")
    if any(r.get("protocol_id")!=PROTOCOL_ID for r in rows): raise ValueError("Mixed or missing protocol identity")
    ids=set(); acquisitions={}; trials=set(); phases={}; volume_phase={}; image_allocation={}; counts=defaultdict(Counter); observed=defaultdict(Counter); run_images=defaultdict(set); seen_images=defaultdict(set); passed_train=defaultdict(set)
    for r in rows:
        required=("sample_id","subject_id","run_id","trial_id","stimulus_id","category","structure","composition","task","split","image_partition","acquisition_phase","acquisition_id","qc_status")
        if any(not str(r.get(k,"")).strip() for k in required): raise ValueError("Protocol response is missing identity/partition/QC fields")
        if r["sample_id"] in ids: raise ValueError("Duplicate sample_id")
        ids.add(r["sample_id"])
        if r["task"]!="single": raise ValueError("Paired task has no single-object beta target")
        if r["qc_status"] not in {"pass","excluded","pending"}: raise ValueError("Unknown QC state")
        if r.get("acquisition_status")=="planned" or r.get("record_type")=="acquisition_schedule_not_observed_events":
            raise ValueError("Planned schedule is not observed response data")
        split=r["split"]; phase=r["acquisition_phase"]
        allowed={"original":{"train","val","aux_unseen_test"},"independent_test":{"seen_test","unseen_test"}}
        if phase not in allowed or split not in allowed[phase]: raise ValueError("Main test must come from independent_test; original unseen is auxiliary")
        expected_image={"train":"train","val":"val","aux_unseen_test":"unseen_test","seen_test":"train","unseen_test":"unseen_test"}[split]
        if r["image_partition"]!=expected_image: raise ValueError("Image and response partitions conflict")
        if split=="seen_test" and str(r.get("selected_seen_test","")).lower() not in {"true","1"}: raise ValueError("Seen query not selected by image plan")
        stim=r["stimulus_id"]; label=(r["category"],r["structure"],r["image_partition"])
        if stim in image_allocation and image_allocation[stim]!=label: raise ValueError("Image allocation differs across responses/subjects")
        image_allocation[stim]=label
        scope=(r["subject_id"],r["run_id"])
        if scope in phases and phases[scope]!=phase: raise ValueError("Training/original and main test share a run")
        phases[scope]=phase
        event=scope+(r["acquisition_id"],)
        trial=scope+(r["trial_id"],)
        if event in acquisitions or trial in trials: raise ValueError("Same acquisition/trial cannot supply multiple independent response samples")
        trials.add(trial)
        acquisitions[event]=split
        ikey=(r["subject_id"],phase,stim)
        if ikey in run_images: raise ValueError("Each original/main image has one beta; no cross-repeat averaging")
        run_images[ikey].add(r["sample_id"])
        if int(r.get("n_repetitions",1))!=1 or len(_array(r.get("source_sample_ids")))>1: raise ValueError("Main protocol forbids repeat-averaged responses")
        for source in ([dict(run_id=r["run_id"],source_volumes=_array(r.get("source_volumes")))]+_array(r.get("source_volume_records"))):
            for v in _array(source["source_volumes"]):
                if not isinstance(v,int) or v<0: raise ValueError("Invalid source volume")
                key=(r["subject_id"],str(source["run_id"]),v)
                if key in volume_phase and volume_phase[key]!=phase: raise ValueError("Original/main test share contributing volumes")
                volume_phase[key]=phase
        counts[r["subject_id"]][split]+=r["qc_status"]=="pass"
        observed[r["subject_id"]][split]+=1
        if split=="train" and r["qc_status"]=="pass": passed_train[r["subject_id"]].add(stim)
        if split=="seen_test" and r["qc_status"]=="pass": seen_images[r["subject_id"]].add(stim)
    # Pre-QC counts bound the number of observed responses.
    for subject,c in observed.items():
        if any(c[k]>v for k,v in EXPECTED.items()): raise ValueError("Response count exceeds the declared protocol")
        if len({run for (sub,run),phase in phases.items() if sub==subject and phase=="independent_test"})>1: raise ValueError("Protocol has one independent main-test run per subject")
        if len({run for (sub,run),phase in phases.items() if sub==subject and phase=="original"})>4: raise ValueError("Protocol has four original single-object runs")
    for (subject,run,v),phase in volume_phase.items():
        if (subject,run) in phases and phases[(subject,run)]!=phase: raise ValueError("Source volume belongs to the other acquisition phase")
    warnings=[]
    for subject,images in seen_images.items():
        if images-passed_train[subject]: warnings.append(f"{subject}: seen images lost training responses after QC; report this limitation")
    if require_seen and not any(c["seen_test"] for c in counts.values()): raise ValueError("No acquired QC-passed independent seen-test responses")
    if any(r["qc_status"]=="pending" for r in rows): warnings.append("QC pending records cannot enter prepared training/query bundles")
    return {"valid":True,"protocol_id":PROTOCOL_ID,"expected_pre_qc_per_subject":EXPECTED,"observed_per_subject":{s:dict(c) for s,c in observed.items()},"passed_per_subject":{s:dict(c) for s,c in counts.items()},"n_samples":len(rows),"subjects":sorted(counts),"warnings":warnings,"shared_original_run_glm":"allowed_image_level_split_not_independent_runs","main_test_run_isolation":True,"fingerprint":digest_json(rows)}


# Sample manifests

REQUIRED_FIELDS = ("sample_id", "subject_id", "run_id", "trial_id", "stimulus_id",
                   "task", "category", "structure", "composition", "split", "acquisition_id")
SPLITS = {"train", "val", "seen_test", "unseen_test"}


def load_manifest(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError("Missing or duplicate CSV header")
        rows=[{k: (v.strip() if v is not None else "") for k, v in r.items()} for r in reader]
        if any(r.get("protocol_id")=="tod_reanalysis_2026" for r in rows):
            rows=canonical_rows(rows)
        return rows


def save_manifest(rows, path):
    rows = list(rows)
    extras = sorted({k for r in rows for k in r} - set(REQUIRED_FIELDS))
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(REQUIRED_FIELDS) + extras)
        w.writeheader(); w.writerows(rows)


def manifest_fingerprint(rows):
    return hashlib.sha256(json.dumps(list(rows), sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def _volumes(value):
    if value in (None, ""):
        return []
    result = json.loads(value) if isinstance(value, str) else value
    if not isinstance(result, list) or any(not isinstance(i, int) or i < 0 for i in result):
        raise ValueError("source_volumes must be a JSON list of nonnegative integer indices")
    return result


def validate_manifest(rows, dataset="tod", require_seen=False):
    """Validate sample, acquisition, and split identities.
    
    Acquisition IDs are scoped to subject and run. TOD seen-test queries require
    independent responses to training images; NSD seen-test uses distinct images."""
    rows = list(rows); dataset = dataset.lower()
    if any(r.get("protocol_id")=="tod_reanalysis_2026" for r in rows):
        if dataset!="tod": raise ValueError("TOD reanalysis marker cannot be used for another dataset")
        return validate_protocol_manifest(rows, require_seen=require_seen)
    if dataset not in {"tod", "god", "nsd", "hcp", "synthetic"}:
        raise ValueError(f"Unknown dataset {dataset}")
    if not rows:
        raise ValueError("Manifest is empty")
    ids = set(); groups = defaultdict(set); trial_groups = defaultdict(set)
    volume_splits = defaultdict(set); stimulus_labels = {}; stimulus_assignments = defaultdict(set)
    stimulus_subjects = defaultdict(lambda: defaultdict(set)); composition_labels = {}
    for i, row in enumerate(rows):
        mandatory = REQUIRED_FIELDS if dataset != "hcp" else (
            "sample_id", "subject_id", "run_id", "task", "split", "acquisition_id")
        absent = [k for k in mandatory if not str(row.get(k, "")).strip()]
        if absent:
            raise ValueError(f"Row {i}: missing fields {absent}")
        sid = row["sample_id"]
        if sid in ids:
            raise ValueError(f"Duplicate sample_id: {sid}")
        ids.add(sid)
        split = row["split"]
        if split not in SPLITS:
            raise ValueError(f"Invalid split {split}: use {sorted(SPLITS)}")
        if dataset == "hcp":
            if row["task"] not in {"rest", "resting"}:
                raise ValueError("HCP MAE expects resting-state inputs")
        elif row["task"] != "single":
            raise ValueError("Decoder manifest accepts single-object trials only; paired trials have joint responses")
        scope = (row["subject_id"], row["run_id"])
        groups[scope + (row["acquisition_id"],)].add(split)
        if row.get("source_acquisitions"):
            sources = json.loads(row["source_acquisitions"]) if isinstance(row["source_acquisitions"], str) else row["source_acquisitions"]
            for source_run, source_acquisition in sources:
                groups[(row["subject_id"], str(source_run), str(source_acquisition))].add(split)
        if row.get("trial_id"):
            trial_groups[scope + (row["trial_id"],)].add(split)
        for v in _volumes(row.get("source_volumes")):
            volume_splits[scope + (v,)].add(split)
        if row.get("source_volume_records"):
            records = json.loads(row["source_volume_records"]) if isinstance(row["source_volume_records"], str) else row["source_volume_records"]
            for source in records:
                for v in _volumes(source["source_volumes"]):
                    volume_splits[(row["subject_id"], str(source["run_id"]), v)].add(split)
        if dataset == "hcp":
            continue
        stim = row["stimulus_id"]
        label = (row["category"], row["structure"], row["composition"])
        if stim in stimulus_labels and stimulus_labels[stim] != label:
            raise ValueError(f"Inconsistent annotations for stimulus {stim}")
        stimulus_labels[stim] = label
        comp = row["composition"]
        if comp in composition_labels and composition_labels[comp] != label[:2]:
            raise ValueError(f"Composition {comp} maps to inconsistent category/structure")
        composition_labels[comp] = label[:2]
        stimulus_assignments[stim].add(split)
        stimulus_subjects[stim][row["subject_id"]].add(split)
    for name, mapping in (("acquisition", groups), ("trial", trial_groups), ("source volume", volume_splits)):
        bad = [k for k, v in mapping.items() if len(v) > 1]
        if bad:
            raise ValueError(f"Leakage: same {name} assigned to different splits: {bad[:3]}")
    if dataset == "hcp":
        run_splits = defaultdict(set)
        for r in rows: run_splits[(r["subject_id"], r["run_id"])].add(r["split"])
        if any(len(v) > 1 for v in run_splits.values()):
            raise ValueError("HCP temporal samples must remain grouped by complete run")
    else:
        train = [r for r in rows if r["split"] == "train"]
        unseen = [r for r in rows if r["split"] == "unseen_test"]
        train_stim = {r["stimulus_id"] for r in train}
        train_comp = {r["composition"] for r in train}
        if train_stim & {r["stimulus_id"] for r in unseen}:
            raise ValueError("Unseen-test stimulus overlaps training")
        if dataset in {"tod", "nsd"} and train_comp & {r["composition"] for r in unseen}:
            raise ValueError("Unseen-test composition overlaps training")
        if dataset == "god":
            category_key = "official_category" if any(r.get("official_category") for r in rows) else "category"
            if any(not r.get(category_key) for r in rows): raise ValueError("Incomplete official GOD category identities")
            fit_categories = {r[category_key] for r in rows if r["split"] in {"train", "val"}}
            if fit_categories & {r[category_key] for r in unseen}:
                raise ValueError("GOD official test categories must be disjoint from training/validation")
        if dataset == "nsd":
            categories = {r["category"] for r in train}; structures = {r["structure"] for r in train}
            if any(r["category"] not in categories or r["structure"] not in structures for r in unseen):
                raise ValueError("NSD unseen composition constituents must each occur in training")
        for stim, assignments in stimulus_assignments.items():
            if dataset in {"nsd", "god"} and len(assignments) > 1:
                raise ValueError(f"All repetitions/subjects for {stim} must share a split")
            if "unseen_test" in assignments and len(assignments) > 1:
                raise ValueError(f"Held-out stimulus {stim} occurs in another split")
            families = [{"familiar" if s in {"train", "seen_test"} else s for s in v}
                        for v in stimulus_subjects[stim].values()]
            if any(v != families[0] for v in families):
                raise ValueError(f"Stimulus partition differs across subjects: {stim}")
        seen = [r for r in rows if r["split"] == "seen_test"]
        if require_seen and not seen:
            raise ValueError("Seen-test required but no independently acquired held-out responses supplied")
        for r in seen:
            if r["composition"] not in train_comp:
                raise ValueError("Seen-test composition is absent from training")
            if dataset == "tod":
                matching = [t for t in train if t["subject_id"] == r["subject_id"] and t["stimulus_id"] == r["stimulus_id"]]
                if not matching:
                    raise ValueError("TOD seen-test needs an independently acquired repeat of a training image for this subject")
    warnings = []
    if not all(r.get("source_volumes") for r in rows):
        warnings.append("source_volumes missing: acquisition identities checked, shared-volume provenance cannot be fully checked")
    if dataset == "tod" and not any(r["split"] == "seen_test" for r in rows):
        warnings.append("No independent TOD seen-test responses; S/HM/AUC protocol is not ready")
    return {"valid": True, "dataset": dataset, "n_samples": len(rows),
            "subjects": sorted({r["subject_id"] for r in rows}),
            "counts": dict(Counter(r["split"] for r in rows)),
            "fingerprint": manifest_fingerprint(rows), "warnings": warnings}


def audit_manifest(path, dataset="tod", require_seen=False):
    try:
        return validate_manifest(load_manifest(path), dataset, require_seen)
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        return {"valid": False, "dataset": dataset, "errors": [str(exc)]}


# Split assignment

def import_author_split(manifest_path, assignments_path, output_path=None, dataset="tod", require_seen=False):
    """Import a complete sample_id-to-split mapping and validate its assignments."""
    rows = load_manifest(manifest_path)
    assignments = load_manifest(assignments_path)
    mapping = {}
    for a in assignments:
        if not a.get("sample_id") or not a.get("split") or a["sample_id"] in mapping:
            raise ValueError("Each assignment requires a unique sample_id and split")
        mapping[a["sample_id"]] = a["split"]
    if set(mapping) != {r["sample_id"] for r in rows}:
        raise ValueError("Author split IDs must match inventory exactly; no silent drop or extra sample")
    result = [dict(r, split=mapping[r["sample_id"]]) for r in rows]
    report = validate_manifest(result, dataset, require_seen)
    report["split_origin"] = "imported_assignments"
    if output_path:
        save_manifest(result, output_path)
        Path(str(output_path) + ".audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return result, report


def build_proposed_tod_split(rows, *, unseen_stimulus_ids, validation_stimulus_ids=(), seen_acquisition_keys=(), require_seen=True):
    """Assign splits from selected images and independent acquisition keys.
    
    seen_acquisition_keys contains (subject_id, run_id, acquisition_id) triples.
    All responses derived from one acquisition receive the same assignment."""
    rows = list(rows)
    unseen = set(map(str, unseen_stimulus_ids)); val = set(map(str, validation_stimulus_ids))
    seen_keys = {tuple(map(str, k)) for k in seen_acquisition_keys}
    if unseen & val:
        raise ValueError("Unseen and validation stimulus selections overlap")
    inventory = {r["stimulus_id"] for r in rows}
    keys = {(r["subject_id"], r["run_id"], r["acquisition_id"]) for r in rows}
    if (unseen | val) - inventory or seen_keys - keys:
        raise ValueError("Selected stimulus/acquisition does not exist in inventory")
    if require_seen and not seen_keys:
        raise ValueError("Specify independent repeated acquisitions for TOD seen-test; adjacent TRs are not repeats")
    out = []
    for row in rows:
        key = (row["subject_id"], row["run_id"], row["acquisition_id"])
        if key in seen_keys and row["stimulus_id"] in unseen | val:
            raise ValueError("Seen acquisition also assigned an image-heldout split")
        split = "unseen_test" if row["stimulus_id"] in unseen else "val" if row["stimulus_id"] in val else "seen_test" if key in seen_keys else "train"
        out.append(dict(row, split=split))
    report = validate_manifest(out, "tod", require_seen)
    report.update(split_origin="explicit_image_and_acquisition_selection", selection_fingerprint=manifest_fingerprint(out))
    return out, report


# Dataset adapters

def import_god_metadata(records, annotations, *, check_official_counts=True):
    """Convert official GOD partitions and image annotations into sample records."""
    rows = []
    for record in records:
        r = dict(record)
        partition = r.pop("official_partition", None)
        if partition not in {"train", "test"}: raise ValueError("Missing official GOD partition")
        stim = str(r["stimulus_id"])
        if stim not in annotations: raise ValueError(f"No checked GOD annotation for {stim}")
        a = annotations[stim]
        if not a.get("category") or not a.get("structure"): raise ValueError("Incomplete GOD annotation")
        official_category = r.get("official_category") or r.get("category")
        if not official_category:
            raise ValueError("GOD records require official_category before semantic annotation mapping")
        r.update(stimulus_id=stim, category=a["category"], structure=a["structure"],
                 official_category=str(official_category),
                 composition=a["category"]+"::"+a["structure"], task="single",
                 split="train" if partition == "train" else "unseen_test")
        rows.append(r)
    report = validate_manifest(rows, "god")
    if check_official_counts:
        for subject in report["subjects"]:
            s = [r for r in rows if r["subject_id"] == subject]
            train_ids = {r["stimulus_id"] for r in s if r["split"] == "train"}
            test_ids = {r["stimulus_id"] for r in s if r["split"] == "unseen_test"}
            train_cats = {r["official_category"] for r in s if r["split"] == "train"}
            test_cats = {r["official_category"] for r in s if r["split"] == "unseen_test"}
            if (len(train_ids), len(test_ids), len(train_cats), len(test_cats)) != (1200, 50, 150, 50):
                raise ValueError(f"{subject}: official GOD 1200/50 images and 150/50 categories not satisfied")
    return rows, report


def nsd_common_image_ids(records, subjects=("1", "2", "5", "7")):
    """Return image IDs with valid responses in every requested subject."""
    sets = {str(s): set() for s in subjects}
    for r in records:
        subject = str(r["subject_id"])
        if subject in sets and r.get("valid_response", True) in (True, 1, "1", "true", "True"):
            sets[subject].add(str(r["stimulus_id"]))
    return sorted(set.intersection(*sets.values())) if sets else []


def import_nsd_subset(records, selected_ids, split_by_image, annotations, *, subjects=("1", "2", "5", "7"),
                      expected_candidates=300, require_multiple_exemplars=True):
    """Import selected NSD images; keep all repetitions of each image in one split."""
    records = list(records); selected_ids = list(map(str, selected_ids))
    if len(selected_ids) != len(set(selected_ids)): raise ValueError("Duplicate NSD selected image IDs")
    if expected_candidates is not None and len(selected_ids) != expected_candidates:
        raise ValueError(f"Expected explicit {expected_candidates}-image selection")
    common = set(nsd_common_image_ids(records, subjects))
    if set(selected_ids) - common: raise ValueError("Selected image lacks a valid response for some requested subject")
    accepted_ids = []; excluded = {}
    for stim in selected_ids:
        a = annotations.get(stim, {})
        if a.get("status") == "excluded" and a.get("human_accepted") is False:
            reason = a.get("exclusion_reason") or a.get("rationale")
            if not reason: raise ValueError("Excluded NSD candidate needs an explicit reason")
            excluded[stim] = reason
        elif a.get("status") == "accepted" and a.get("human_accepted") is True:
            accepted_ids.append(stim)
        else:
            raise ValueError(f"Every NSD candidate requires an explicit human decision: {stim}")
    if not accepted_ids: raise ValueError("No accepted NSD candidates")
    if set(split_by_image) != set(accepted_ids): raise ValueError("Image split assignments must match accepted IDs exactly")
    subjects = set(map(str, subjects)); rows = []
    for r0 in records:
        stim = str(r0["stimulus_id"])
        if stim not in accepted_ids or str(r0["subject_id"]) not in subjects: continue
        if r0.get("valid_response", True) not in (True, 1, "1", "true", "True"): continue
        a = annotations.get(stim, {})
        if a.get("human_accepted") is not True or a.get("status") != "accepted":
            raise ValueError(f"NSD annotation requires explicit human acceptance: {stim}")
        if not a.get("category") or not a.get("structure"): raise ValueError("Incomplete NSD labels")
        r = dict(r0)
        r.update(subject_id=str(r["subject_id"]), stimulus_id=stim, task="single",
                 category=a["category"], structure=a["structure"],
                 composition=a["category"]+"::"+a["structure"], split=split_by_image[stim])
        rows.append(r)
    report = validate_manifest(rows, "nsd", require_seen=True)
    cells = defaultdict(set)
    for r in rows: cells[r["composition"]].add(r["stimulus_id"])
    if require_multiple_exemplars and any(len(v) < 2 for v in cells.values()):
        raise ValueError("NSD retained compositions require multiple distinct image exemplars")
    report["candidate_ids"] = selected_ids
    report["accepted_ids"] = accepted_ids
    report["excluded_candidates"] = excluded
    report["n_candidates"] = len(selected_ids)
    report["n_accepted_images"] = len(accepted_ids)
    return rows, report


def validate_hcp_runs(records, *, require_subject_disjoint=False):
    report = validate_manifest(records, "hcp")
    if require_subject_disjoint:
        groups = defaultdict(set)
        for r in records: groups[r["subject_id"]].add(r["split"])
        if any(len(v) > 1 for v in groups.values()):
            raise ValueError("Requested HCP subject-disjoint validation is violated")
    report["subject_disjoint_required"] = require_subject_disjoint
    return report
