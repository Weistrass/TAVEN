"""Compare archived legacy TAVEN predictions with an absolute-SVE run."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from bootstrap import arrange_by_image, calculate, classify_answer, interval, SETTINGS, METRICS, write_csv
from common import atomic_json, fingerprint


DEFAULT_BEFORE = "/share/m2v_intern/huangwenwang03/benchmarks/pope_ci_llava15"
DEFAULT_AFTER = DEFAULT_BEFORE + "_abs"


def read_config(root, expected_mode):
    config = json.loads((root / "config.json").read_text())
    stable = {key: value for key, value in config.items() if key != "fingerprint"}
    if fingerprint(stable) != config.get("fingerprint"):
        raise ValueError("Invalid configuration fingerprint: " + str(root))
    if config.get("sve_logit_mode", "legacy") != expected_mode:
        raise ValueError("Unexpected SVE mode: " + str(root))
    ids = [str(sample["question_id"]) for sample in config["samples"]]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate sample IDs: " + str(root))
    if config["sample_count"] != len(ids):
        raise ValueError("Sample count mismatch: " + str(root))
    return config


def check_compatible(before, after):
    allowed = {"fingerprint", "code_sha256", "sve_logit_mode", "samples"}
    differences = [key for key in sorted(set(before) | set(after))
                   if key not in allowed and before.get(key) != after.get(key)]
    first = {str(row["question_id"]): row for row in before["samples"]}
    second = {str(row["question_id"]): row for row in after["samples"]}
    if first != second:
        differences.append("samples (IDs, questions, images, labels, settings or seed positions)")
    if differences:
        raise ValueError("Incompatible experiments: " + ", ".join(differences))


def read_predictions(root, config, samples, io_workers):
    paths = sorted((root / "records/taven").glob("*.json"))
    expected = {str(sample["question_id"]): sample for sample in samples}
    if len(paths) != len(expected):
        raise ValueError("Expected exactly %d prediction files in %s; found %d"
                         % (len(expected), root, len(paths)))

    def read(path):
        record = json.loads(path.read_text())
        qid = str(record.get("question_id"))
        if qid not in expected or path.stem != qid:
            raise ValueError("Unexpected or duplicate prediction ID: " + str(path))
        if record.get("status") != "complete" or record.get("fingerprint") != config["fingerprint"]:
            raise ValueError("Incomplete or mismatched record: " + str(path))
        if record.get("method") != "taven" or not isinstance(record.get("text"), str):
            raise ValueError("Invalid prediction: " + str(path))
        if record.get("sve_logit_mode", "legacy") != config.get("sve_logit_mode", "legacy"):
            raise ValueError("Record mode mismatch: " + str(path))
        sample = expected[qid]
        for key in ("image", "category", "label"):
            if record.get(key) != sample[key]:
                raise ValueError("Record metadata mismatch (%s): %s" % (key, path))
        if record.get("prompt") != sample["question"] or record.get("seed") != config["seed"] + sample["position"]:
            raise ValueError("Prompt or seed mismatch: " + str(path))
        return qid, classify_answer(record["text"])

    predictions = {}
    with ThreadPoolExecutor(max_workers=io_workers) as pool:
        for index, (qid, prediction) in enumerate(pool.map(read, paths), 1):
            if qid in predictions:
                raise ValueError("Duplicate prediction ID: " + qid)
            predictions[qid] = prediction
            if index % 1000 == 0:
                print("LOADED %s %d/%d" % (root.name, index, len(paths)), flush=True)
    return [predictions[str(sample["question_id"])] for sample in samples]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, default=Path(DEFAULT_BEFORE))
    parser.add_argument("--after", type=Path, default=Path(DEFAULT_AFTER))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resamples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--io-workers", type=int, default=32)
    args = parser.parse_args()
    if args.resamples < 1 or args.io_workers < 1:
        parser.error("--resamples and --io-workers must be positive")
    before = read_config(args.before, "legacy")
    after = read_config(args.after, "absolute")
    check_compatible(before, after)
    samples = sorted(before["samples"], key=lambda row: str(row["question_id"]))
    if len(samples) != 9000:
        raise ValueError("Formal comparison requires 9000 samples in each experiment")
    values = {name: read_predictions(root, config, samples, args.io_workers)
              for name, root, config in (("before", args.before, before), ("after", args.after, after))}
    images, labels, predictions = arrange_by_image(samples, values)
    if len(images) != 500 or labels.shape != (500, 3, 6):
        raise ValueError("Expected 500 images with six questions in each of three settings")
    print("BOOTSTRAP resamples=%d seed=%d" % (args.resamples, args.seed), flush=True)
    old_point, old_draws = calculate(labels, predictions["before"], args.resamples, args.seed)
    new_point, new_draws = calculate(labels, predictions["after"], args.resamples, args.seed)
    low, high = interval(new_draws - old_draws)
    rows = []
    lines = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r"Setting & Before Acc & After Acc & $\Delta$Acc [95\% CI] & Before F1 & After F1 & $\Delta$F1 [95\% CI] \\",
             r"\midrule"]
    for setting_id, setting in enumerate(SETTINGS):
        row = {"setting": setting}
        cells = [setting.title()]
        for metric_id, metric in enumerate(METRICS):
            old = float(old_point[setting_id, metric_id])
            new = float(new_point[setting_id, metric_id])
            lo, hi = float(low[setting_id, metric_id]), float(high[setting_id, metric_id])
            row.update({metric + "_before": old, metric + "_after": new,
                        metric + "_difference": new - old, metric + "_ci_low": lo,
                        metric + "_ci_high": hi})
            cells.extend(["%.2f" % old, "%.2f" % new, "%+.2f [%+.2f, %+.2f]" % (new - old, lo, hi)])
        rows.append(row)
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    output = args.output or args.after / "comparison_to_legacy"
    output.mkdir(parents=True, exist_ok=True)
    protocol = {"difference": "absolute minus legacy, percentage points",
                "resampling_unit": "image cluster", "image_clusters": len(images),
                "resamples": args.resamples, "seed": args.seed,
                "confidence_interval": "two-sided 95% percentile; no multiple-comparison correction",
                "scope": "Test-sample uncertainty conditional on fixed inference configuration",
                "parameters": after["parameters"]["taven"],
                "before": str(args.before.resolve()), "after": str(args.after.resolve()),
                "before_fingerprint": before["fingerprint"], "after_fingerprint": after["fingerprint"],
                "before_code_sha256": before.get("code_sha256", {}),
                "after_code_sha256": after.get("code_sha256", {}),
                "provenance_note": "Historical runs may lack model-source hashes; configuration checks cannot establish source equivalence retroactively."}
    atomic_json(output / "comparison.json", {"protocol": protocol, "results": rows})
    write_csv(output / "comparison.csv", rows)
    (output / "comparison.tex").write_text(
        "% Absolute minus legacy, percentage points; 95% unadjusted paired image-cluster bootstrap CI.\n"
        + "\n".join(lines) + "\n")
    print(json.dumps(rows, indent=2))
    print("SAVED", output)


if __name__ == "__main__":
    main()
