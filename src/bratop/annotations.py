"""Image annotations, inter-rater agreement, and adjudication."""
from __future__ import annotations
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

STRUCTURES = ("Circular", "Ellipsoidal", "Triangular", "Rhombic", "Rectangular", "Strip-like", "Wedge-like", "Linear")
CATEGORIES = ("Animal", "Fruit", "Musical", "Sports", "Tool", "Vegetable", "Vehicle", "Furniture",
              "Clothing", "Appliance", "Container", "Prepared-food", "Beverage", "Electronic-device",
              "Kitchenware", "Tableware", "Stationery", "Toy", "Accessory", "Plant", "Building", "Hardware",
              "Machinery", "Textile", "Footwear", "Headwear", "Bag", "Personal-care", "Cosmetic", "Jewelry",
              "Book", "Paper-product", "Packaging", "Sign-symbol", "Natural-object", "Household-object",
              "Body-part", "Cleaning-supply", "Medical-supply", "Office-supply", "Outdoor-equipment",
              "Bathroom-object", "Bedroom-object", "Lighting", "Decoration", "Communication-device",
              "Optical-device", "Timepiece", "Safety-equipment", "Gardening-supply", "Travel-gear",
              "Baby-product", "Game", "Exercise-equipment", "Laboratory equipment", "Weapon", "Pet supply",
              "Craft material", "Currency", "Weather accessory")

QWEN_PROMPT = """Inspect only the supplied image. Do not use brain responses, participant identity,
train/test membership, or model decoding scores. Identify one dominant object and its semantic
category and dominant two-dimensional appearance. Choose exactly one category from {categories}
and one structure from {structures}. If no single dominant object can be identified, severe
occlusion/viewpoint ambiguity prevents a reliable judgment, or no vocabulary label fits, mark
status=excluded and provide a reason. Do not force a label. Return JSON fields stimulus_id,
dominant_object, category, structure, status (proposed or excluded), exclusion_reason,
ambiguity_reason. These are proposed image annotations requiring independent human acceptance.
"""


def annotation_prompt():
    return QWEN_PROMPT.format(categories=", ".join(CATEGORIES), structures=", ".join(STRUCTURES))


def make_rater_template(stimulus_ids, path, raters=("rater_1", "rater_2", "rater_3")):
    if len(set(raters)) != 3 or len(raters) != 3: raise ValueError("Exactly three independent raters required")
    ids = list(map(str, stimulus_ids))
    if len(set(ids)) != len(ids): raise ValueError("Duplicate stimulus IDs")
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["stimulus_id", "rater_id", "structure", "category", "excluded", "reason"])
        w.writeheader()
        for sid in ids:
            for rater in raters: w.writerow({"stimulus_id": sid, "rater_id": rater})


def fleiss_kappa(counts):
    counts = np.asarray(counts, dtype=float)
    if counts.ndim != 2 or not len(counts) or np.any(counts < 0) or not np.isfinite(counts).all() or not np.equal(counts, np.floor(counts)).all():
        raise ValueError("Expected nonnegative integer item-by-label counts")
    totals = counts.sum(axis=1)
    if np.any(totals != totals[0]) or totals[0] < 2: raise ValueError("Each item needs the same number (>=2) of raters")
    n = totals[0]
    agreement = ((counts**2).sum(axis=1) - n) / (n*(n-1))
    p = counts.sum(axis=0) / (len(counts)*n)
    chance = np.sum(p**2)
    if np.isclose(chance, 1): raise ValueError("Kappa undefined when all ratings occupy a single category")
    return float((agreement.mean()-chance)/(1-chance))


def rater_agreement(records, field="structure"):
    vocabulary = STRUCTURES if field == "structure" else CATEGORIES if field == "category" else None
    if vocabulary is None: raise ValueError("field must be structure or category")
    groups = defaultdict(dict)
    for r in records:
        sid = str(r["stimulus_id"]); rid = str(r["rater_id"])
        if rid in groups[sid]: raise ValueError("Duplicate rater for stimulus")
        if r.get(field) not in vocabulary: raise ValueError(f"Missing/unknown {field} label")
        groups[sid][rid] = r[field]
    if not groups or any(len(v) != 3 for v in groups.values()): raise ValueError("Every included image requires three independent ratings")
    counts = np.zeros((len(groups), len(vocabulary)), dtype=int)
    for i, ratings in enumerate(groups.values()):
        for label in ratings.values(): counts[i, vocabulary.index(label)] += 1
    return {"field": field, "n_images": len(groups), "raters_per_image": 3, "fleiss_kappa": fleiss_kappa(counts)}


def adjudicate_annotations(ratings, decisions):
    """Apply per-image decisions and retain a hash of the independent ratings."""
    grouped = defaultdict(list)
    for r in ratings: grouped[str(r["stimulus_id"])].append(r)
    if set(decisions) != set(grouped): raise ValueError("Explicit adjudication required for every image")
    result = {}
    for sid, records in grouped.items():
        if len(records) != 3 or len({r["rater_id"] for r in records}) != 3:
            raise ValueError("Three distinct independent raters required")
        for r in records:
            if r.get("structure") not in STRUCTURES or r.get("category") not in CATEGORIES:
                raise ValueError("Invalid independent rating")
        d = dict(decisions[sid])
        if not d.get("adjudicator") or not d.get("rationale") or not d.get("date"):
            raise ValueError("Adjudication needs adjudicator, rationale and date")
        if d.get("status") == "accepted":
            if d.get("structure") not in STRUCTURES or d.get("category") not in CATEGORIES:
                raise ValueError("Unknown consensus label")
            d["human_accepted"] = True
        elif d.get("status") == "excluded":
            d["human_accepted"] = False
        else: raise ValueError("Adjudication status must be accepted/excluded")
        d["ratings_sha256"] = hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()
        result[sid] = d
    return result


def cramers_v(categories, structures):
    if len(categories) != len(structures) or not len(categories): raise ValueError("Aligned nonempty labels required")
    cats = sorted(set(categories)); shapes = sorted(set(structures))
    if min(len(cats), len(shapes)) < 2: raise ValueError("Cramer's V needs at least two levels per variable")
    observed = np.zeros((len(cats), len(shapes)))
    for c, s in zip(categories, structures): observed[cats.index(c), shapes.index(s)] += 1
    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0)) / observed.sum()
    chi2 = np.sum((observed-expected)**2/expected)
    return float(np.sqrt(chi2/(observed.sum()*min(len(cats)-1,len(shapes)-1))))


def paired_cue_target(left, right, cue):
    field = {"semantic": "category", "category": "category", "structure": "structure"}.get(cue)
    if field is None: raise ValueError("Cue must be semantic/category or structure")
    if not left.get(field) or not right.get(field): raise ValueError("Missing cue labels")
    return int(left[field] == right[field])


def export_qwen_requests(images, output_path, *, model, revision, temperature):
    """Write image annotation requests as JSONL for external processing."""
    if not model or not revision or temperature is None: raise ValueError("Explicit model/revision/temperature required")
    prompt = annotation_prompt(); prompt_hash = hashlib.sha256(prompt.encode()).hexdigest()
    requests = []
    for record in images:
        allowed = {"stimulus_id", "image_path"}
        if set(record)-allowed: raise ValueError("Annotation inputs may contain image ID/path only")
        path = Path(record["image_path"])
        if not path.is_file(): raise ValueError(f"Missing image {path}")
        requests.append({**record, "image_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                         "model": model, "revision": revision, "temperature": float(temperature),
                         "prompt": prompt, "prompt_sha256": prompt_hash})
    ids = [str(r["stimulus_id"]) for r in requests]
    if len(ids) != len(set(ids)): raise ValueError("Duplicate image IDs")
    Path(output_path).write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in requests), encoding="utf-8")
    return {"n_requests": len(requests), "prompt_sha256": prompt_hash, "sent_to_external_service": False}


def import_qwen_annotations(requests, responses, human_decisions):
    request_by_id = {str(r["stimulus_id"]): r for r in requests}
    response_by_id = {str(r["stimulus_id"]): r for r in responses}
    if len(request_by_id) != len(requests) or len(response_by_id) != len(responses): raise ValueError("Duplicate annotation ID")
    if set(request_by_id) != set(response_by_id) or set(request_by_id) != set(human_decisions):
        raise ValueError("Requests, responses and human decisions must have exactly matching IDs")
    accepted = {}
    for sid, r in response_by_id.items():
        d = human_decisions[sid]
        if not d.get("reviewer") or not d.get("date") or not d.get("rationale"): raise ValueError("Human audit record missing")
        if d.get("status") not in {"accepted", "excluded"}: raise ValueError("Human status must be accepted/excluded")
        out = dict(r); out.update(d)
        if d["status"] == "accepted" and (out.get("category") not in CATEGORIES or out.get("structure") not in STRUCTURES):
            raise ValueError("Accepted labels must be in fixed vocabulary")
        out["human_accepted"] = d["status"] == "accepted"
        out["request_sha256"] = hashlib.sha256(json.dumps(request_by_id[sid], sort_keys=True).encode()).hexdigest()
        accepted[sid] = out
    return accepted
