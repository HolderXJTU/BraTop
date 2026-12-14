"""Command-line boundary. Test labels are read only in evaluation commands."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from .provenance import jsonable, write_json


def evaluate_scores(predictions, labels, output, candidates=None, n_way=None, draws=None):
    from .features import read_rows
    from .evaluation import topk_accuracy, composition_scores, seen_unseen_curve, nway_accuracy
    with np.load(predictions, allow_pickle=False) as f:
        scores = f["scores"]; sample_ids = f["sample_ids"].astype(str).tolist(); candidate_ids = f["candidate_ids"].astype(str).tolist()
    rows = read_rows(labels); by_id = {r["sample_id"]: r for r in rows}
    if len(by_id) != len(rows) or any(i not in by_id for i in sample_ids):
        raise ValueError("Labels must uniquely cover all prediction sample IDs")
    order = {v: i for i, v in enumerate(candidate_ids)}
    targets = np.asarray([order[by_id[s]["target_candidate_id"]] for s in sample_ids])
    result = {"image_topk": topk_accuracy(scores, targets, ks=tuple(k for k in (1, 5, 10) if k <= len(candidate_ids))), "units": "fractions, not percentages", "queries": len(sample_ids)}
    provenance=Path(predictions).with_suffix(".json")
    if provenance.exists():
        source=json.loads(provenance.read_text(encoding="utf-8"))
        if source.get("protocol_id")=="tod_reanalysis_2026":
            if len(candidate_ids)!=420 or source.get("evaluation_phase")!="main_test": raise ValueError("Protocol result must be separately reported as main-test420")
            result.update(protocol_id=source["protocol_id"],evaluation_phase="main_test",candidate_count=420,query_counts_after_qc=source["query_counts_after_qc"],comparable_to_legacy_480_gallery=False)
    if candidates:
        cr = read_rows(candidates); cd = {r["candidate_id"]: r for r in cr}
        if len(cd) != len(cr) or set(cd) != set(candidate_ids):
            raise ValueError("Candidate metadata must match prediction gallery exactly")
        comps = [cd[c]["composition"] for c in candidate_ids]
        cs, unique = composition_scores(scores, comps)
        ci = {str(v): i for i, v in enumerate(unique)}
        ct = np.asarray([ci[comps[i]] for i in targets])
        flags = {}
        for c in candidate_ids:
            value = cd[c]["seen"].lower()
            if value not in ("true", "false", "1", "0"):
                raise ValueError("seen must be true/false or 1/0")
            flag = value in ("true", "1"); comp = cd[c]["composition"]
            if comp in flags and flags[comp] != flag:
                raise ValueError("Composition contains inconsistent seen flags")
            flags[comp] = flag
        result["composition_curve"] = seen_unseen_curve(cs, ct, np.asarray([flags[str(c)] for c in unique]))
    if n_way:
        if not draws:
            raise ValueError("--n-way requires --draws to save/reuse identical sampled candidates across methods")
        draw_path = Path(draws)
        if draw_path.suffix != ".npy":
            raise ValueError("--draws must end in .npy; IDs are stored in the adjacent .json file")
        identity = {"sample_ids": sample_ids, "candidate_ids": candidate_ids, "target_indices": targets.tolist(), "n_way": n_way, "repetitions": 1000}
        if draw_path.exists():
            sidecar = draw_path.with_suffix(".json")
            if not sidecar.exists() or json.loads(sidecar.read_text(encoding="utf-8")) != identity:
                raise ValueError("Candidate draw query/gallery/target identity mismatch")
        existing = np.load(draw_path, allow_pickle=False) if draw_path.exists() else None
        result["nway"] = nway_accuracy(scores, targets, n_way=n_way, repetitions=1000, seed=0, candidate_draws=existing)
        if not draw_path.exists():
            draw_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(draw_path, result["nway"]["candidate_draws"])
            write_json(draw_path.with_suffix(".json"), identity)
        result["nway"].pop("candidate_draws", None)
    write_json(output, result)
    return result


RUN_ARGUMENTS = {
    "seed": ("seed", int, "Training random seed"),
    "num_heads": ("encoder.num_heads", int, "Encoder attention heads"),
    "learning_rate": ("optimizer.lr", float, "AdamW learning rate"),
    "adam_betas": ("optimizer.betas", float, "AdamW beta1 and beta2"),
    "batch_size": ("training.batch_size", int, "Training batch size"),
    "temperature": ("loss.temperature", float, "Contrastive temperature"),
    "decoder_dim": ("mae.decoder_dim", int, "MAE decoder width"),
    "decoder_depth": ("mae.decoder_depth", int, "MAE decoder depth"),
    "decoder_heads": ("mae.decoder_heads", int, "MAE decoder attention heads"),
    "image_plan": ("protocol.image_plan", str, "TOD image allocation CSV"),
    "validation_candidates": ("protocol.validation_candidates", str, "Validation candidate NPZ"),
}


def add_run_arguments(parser):
    for name, (_, dtype, description) in RUN_ARGUMENTS.items():
        options = {"type": dtype, "help": description}
        if name == "adam_betas":
            options["nargs"] = 2
        parser.add_argument("--" + name.replace("_", "-"), **options)


def resolve_run_config(args):
    from .config import load_config
    config = load_config(args.config, args.set)
    for name, (key, _, _) in RUN_ARGUMENTS.items():
        value = getattr(args, name, None)
        if value is None:
            continue
        parts = key.split(".")
        section = config
        for part in parts[:-1]:
            section = section.setdefault(part, {})
        section[parts[-1]] = value
    return config


def main(argv=None):
    parser = argparse.ArgumentParser(description="BraTop training, inference, and data processing.")
    subs = parser.add_subparsers(dest="command", required=True)
    p = subs.add_parser("validate-config"); p.add_argument("config"); p.add_argument("--set", action="append", default=[])
    add_run_arguments(p)
    p = subs.add_parser("audit-manifest"); p.add_argument("manifest"); p.add_argument("--dataset", choices=("tod", "god", "nsd", "hcp"), required=True); p.add_argument("--require-seen", action="store_true"); p.add_argument("--output")
    p = subs.add_parser("prepare"); p.add_argument("--manifest", required=True); p.add_argument("--fmri", required=True); p.add_argument("--teachers", required=True); p.add_argument("--metadata", required=True); p.add_argument("--output", required=True)
    p = subs.add_parser("cache-teachers"); p.add_argument("--manifest", required=True); p.add_argument("--config", required=True); p.add_argument("--output", required=True)
    p = subs.add_parser("build-candidates"); p.add_argument("--teachers", required=True); p.add_argument("--inventory", required=True); p.add_argument("--output", required=True)
    for name in ("pretrain", "train"):
        p = subs.add_parser(name); p.add_argument("--config", required=True); p.add_argument("--data", required=True); p.add_argument("--output", required=True); p.add_argument("--device", default="cpu"); p.add_argument("--resume"); p.add_argument("--set", action="append", default=[]); p.add_argument("--stop-after", type=int)
        add_run_arguments(p)
        if name == "train":
            p.add_argument("--subject", required=True); p.add_argument("--initialize")
        else:
            p.add_argument("--manifest"); p.add_argument("--metadata")
    p = subs.add_parser("export-reference"); p.add_argument("--checkpoint", required=True); p.add_argument("--output", required=True)
    p = subs.add_parser("infer"); p.add_argument("--checkpoint", required=True); p.add_argument("--queries", required=True); p.add_argument("--candidates", required=True); p.add_argument("--output", required=True); p.add_argument("--mode", choices=("visual", "semantic"), default="visual"); p.add_argument("--device", default="cpu"); p.add_argument("--batch-size", type=int, default=64)
    p = subs.add_parser("evaluate"); p.add_argument("--predictions", required=True); p.add_argument("--labels", required=True); p.add_argument("--candidates"); p.add_argument("--output", required=True); p.add_argument("--n-way", type=int); p.add_argument("--draws")
    p = subs.add_parser("preprocess-run"); p.add_argument("--config", required=True); p.add_argument("--output", required=True)
    p = subs.add_parser("extract-spm-betas"); p.add_argument("--mapping", required=True); p.add_argument("--manifest", required=True); p.add_argument("--roi-mask", required=True); p.add_argument("--metadata", required=True); p.add_argument("--output", required=True)
    p = subs.add_parser("protocol-plan"); p.add_argument("--inventory",required=True);p.add_argument("--output",required=True)
    p = subs.add_parser("protocol-assign"); p.add_argument("--acquisitions",required=True);p.add_argument("--plan",required=True);p.add_argument("--output",required=True)
    p = subs.add_parser("import-split"); p.add_argument("--manifest", required=True); p.add_argument("--assignments", required=True); p.add_argument("--dataset", required=True); p.add_argument("--output", required=True); p.add_argument("--require-seen", action="store_true")
    p = subs.add_parser("annotate"); p.add_argument("action", choices=("template", "agreement", "adjudicate", "qwen-export", "qwen-import")); p.add_argument("--input", required=True); p.add_argument("--output", required=True); p.add_argument("--decisions"); p.add_argument("--config"); p.add_argument("--responses"); p.add_argument("--field", choices=("structure", "category"), default="structure")
    p = subs.add_parser("evaluate-retrieval"); p.add_argument("--predictions", required=True); p.add_argument("--relevance", required=True); p.add_argument("--output", required=True)
    p = subs.add_parser("statistics"); p.add_argument("--input", required=True); p.add_argument("--output", required=True)
    p = subs.add_parser("benchmark"); p.add_argument("--checkpoint", required=True); p.add_argument("--queries", required=True); p.add_argument("--candidates", required=True); p.add_argument("--output", required=True); p.add_argument("--device", default="cpu"); p.add_argument("--repetitions", type=int, default=20)
    args = parser.parse_args(argv)
    from .config import load_config, validate_config
    if args.command == "validate-config":
        result = validate_config(resolve_run_config(args))
    elif args.command == "audit-manifest":
        from .data import audit_manifest
        result = audit_manifest(args.manifest, dataset=args.dataset, require_seen=args.require_seen)
        if args.output: write_json(args.output, result)
    elif args.command == "prepare":
        from .features import prepare_bundle
        result = prepare_bundle(args.manifest, args.fmri, args.teachers, args.metadata, args.output)
    elif args.command == "cache-teachers":
        from .features import cache_teachers
        result = cache_teachers(args.manifest, args.output, **load_config(args.config))
    elif args.command == "build-candidates":
        from .features import build_candidate_bank
        result = build_candidate_bank(args.teachers, args.inventory, args.output)
    elif args.command in ("train", "pretrain"):
        from .training import train, pretrain
        common = dict(config=resolve_run_config(args), output=args.output, device=args.device, resume=args.resume, stop_after=args.stop_after)
        result = train(bundle_path=args.data, subject=args.subject, initialize=args.initialize, **common) if args.command == "train" else pretrain(data_path=args.data, manifest=args.manifest, metadata=args.metadata, **common)
        result = {k: v for k, v in result.items() if k != "history"}
    elif args.command == "export-reference":
        from .training import export_reference
        result = export_reference(args.checkpoint, args.output)
    elif args.command == "infer":
        from .training import infer
        result = infer(args.checkpoint, args.queries, args.candidates, args.output, args.mode, args.device, args.batch_size)
    elif args.command == "evaluate":
        result = evaluate_scores(args.predictions, args.labels, args.output, args.candidates, args.n_way, args.draws)
    elif args.command == "preprocess-run":
        from .workflow import preprocess_run
        result = preprocess_run(args.config, args.output)
    elif args.command == "extract-spm-betas":
        from .workflow import extract_spm_betas
        result = extract_spm_betas(args.mapping, args.manifest, args.roi_mask, args.metadata, args.output)
    elif args.command == "protocol-plan":
        from .workflow import protocol_plan_files
        result=protocol_plan_files(args.inventory,args.output)
    elif args.command == "protocol-assign":
        from .workflow import protocol_assign_file
        result=protocol_assign_file(args.acquisitions,args.plan,args.output)
    elif args.command == "import-split":
        from .data import import_author_split
        rows, report = import_author_split(args.manifest, args.assignments, args.output, args.dataset, args.require_seen)
        result = {"output": args.output, "samples": len(rows), "audit": report}
    elif args.command == "annotate":
        from .workflow import annotation_action
        result = annotation_action(args.action, args.input, args.output, args.decisions, args.config, args.responses, args.field)
    elif args.command == "evaluate-retrieval":
        from .workflow import evaluate_retrieval
        result = evaluate_retrieval(args.predictions, args.relevance, args.output)
    elif args.command == "statistics":
        from .workflow import statistics_file
        result = statistics_file(args.input, args.output)
    elif args.command == "benchmark":
        from .workflow import benchmark_checkpoint
        result = benchmark_checkpoint(args.checkpoint, args.queries, args.candidates, args.output, args.device, args.repetitions)
    print(json.dumps(jsonable(result), ensure_ascii=False, indent=2, allow_nan=False))
    if isinstance(result, dict) and result.get("valid") is False:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
