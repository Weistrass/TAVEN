import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import time

import numpy as np

from common import CATEGORIES, METHODS, atomic_json, record_path, valid_record


TABLE2 = {
    "greedy": [88.20, 87.40, 86.10, 85.50, 82.30, 82.10, 85.53, 85.00],
    "vcd": [88.50, 87.60, 86.30, 85.80, 82.30, 82.40, 85.70, 85.27],
    "agla": [87.73, 86.35, 86.47, 85.15, 84.40, 83.26, 86.20, 84.92],
    "vaf": [89.80, 89.40, 87.50, 87.40, 83.40, 82.60, 86.90, 86.47],
    "memvr": [88.50, 87.34, 87.10, 86.01, 85.20, 84.28, 86.93, 85.88],
    "ott": [88.76, 88.30, 86.60, 85.91, 82.93, 82.74, 86.10, 85.65],
    "taven": [89.93, 89.43, 88.33, 87.95, 84.73, 84.79, 87.66, 87.39],
}
SETTINGS = CATEGORIES + ("average",)
METRICS = ("accuracy", "f1")


def classify_answer(text):
    first_sentence = text.split(".", 1)[0].replace(",", "")
    words = first_sentence.split()
    return 0 if any(word in ("No", "no", "not") for word in words) else 1


def metric_pair(labels, predictions):
    labels = np.asarray(labels).reshape(-1)
    predictions = np.asarray(predictions).reshape(-1)
    true_positive = np.sum((labels == 1) & (predictions == 1))
    true_negative = np.sum((labels == 0) & (predictions == 0))
    false_positive = np.sum((labels == 0) & (predictions == 1))
    false_negative = np.sum((labels == 1) & (predictions == 0))
    accuracy = (true_positive + true_negative) / labels.size
    denominator = 2 * true_positive + false_positive + false_negative
    f1 = 0.0 if denominator == 0 else 2 * true_positive / denominator
    return np.array([accuracy, f1], dtype=float) * 100.0


def arrange_by_image(samples, predictions_by_method):
    images = sorted({sample["image"] for sample in samples})
    image_index = {name: index for index, name in enumerate(images)}
    category_index = {name: index for index, name in enumerate(CATEGORIES)}
    grouped = {(image, category): [] for image in images for category in CATEGORIES}
    for position, sample in enumerate(samples):
        grouped[(sample["image"], sample["category"])].append(position)
    sizes = {len(positions) for positions in grouped.values()}
    if len(sizes) != 1:
        raise ValueError("Every image/category group must contain the same number of questions")
    questions_per_group = sizes.pop()
    if questions_per_group == 0:
        raise ValueError("Empty image/category group")
    labels = np.empty((len(images), len(CATEGORIES), questions_per_group), dtype=np.int8)
    predictions = {
        method: np.empty_like(labels) for method in predictions_by_method
    }
    for (image, category), positions in grouped.items():
        positions.sort(key=lambda index: str(samples[index]["question_id"]))
        image_id = image_index[image]
        category_id = category_index[category]
        labels[image_id, category_id] = [
            1 if samples[position]["label"] == "yes" else 0 for position in positions
        ]
        for method, values in predictions_by_method.items():
            predictions[method][image_id, category_id] = [values[position] for position in positions]
    return images, labels, predictions


def calculate(labels, predictions, resamples=1000, seed=42):
    if labels.shape != predictions.shape or labels.ndim != 3:
        raise ValueError("labels and predictions must have matching image/category/question axes")
    image_count = labels.shape[0]
    point = np.empty((4, 2), dtype=float)
    for category_id in range(3):
        point[category_id] = metric_pair(labels[:, category_id], predictions[:, category_id])
    point[3] = point[:3].mean(axis=0)
    rng = np.random.default_rng(seed)
    distribution = np.empty((resamples, 4, 2), dtype=float)
    for iteration in range(resamples):
        selected = rng.integers(0, image_count, size=image_count)
        for category_id in range(3):
            distribution[iteration, category_id] = metric_pair(
                labels[selected, category_id], predictions[selected, category_id]
            )
        distribution[iteration, 3] = distribution[iteration, :3].mean(axis=0)
    return point, distribution


def interval(distribution):
    bounds = np.percentile(distribution, [2.5, 97.5], axis=0)
    return bounds[0], bounds[1]


def write_csv(path, rows):
    path = Path(path)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_latex_scores(path, score_rows, methods):
    lookup = {(row["method"], row["setting"], row["metric"]): row for row in score_rows}
    lines = [
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r"Method & \multicolumn{2}{c}{Random} & \multicolumn{2}{c}{Popular} & \multicolumn{2}{c}{Adversarial} & \multicolumn{2}{c}{Average} \\",
        r" & Acc & F1 & Acc & F1 & Acc & F1 & Acc & F1 \\",
        r"\midrule",
    ]
    for method in methods:
        values = []
        for setting in SETTINGS:
            for metric in METRICS:
                row = lookup[(method, setting, metric)]
                values.append("%.2f [%.2f, %.2f]" % (row["estimate"], row["ci_low"], row["ci_high"]))
        lines.append(method.upper() + " & " + " & ".join(values) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    Path(path).write_text("\n".join(lines) + "\n")


def write_latex_differences(path, rows):
    lookup = {(row["baseline"], row["setting"], row["metric"]): row for row in rows}
    baselines = list(dict.fromkeys(row["baseline"] for row in rows))
    lines = [
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r"Baseline & \multicolumn{2}{c}{Random} & \multicolumn{2}{c}{Popular} & \multicolumn{2}{c}{Adversarial} & \multicolumn{2}{c}{Average} \\",
        r" & $\Delta$Acc & $\Delta$F1 & $\Delta$Acc & $\Delta$F1 & $\Delta$Acc & $\Delta$F1 & $\Delta$Acc & $\Delta$F1 \\",
        r"\midrule",
    ]
    for baseline in baselines:
        values = []
        for setting in SETTINGS:
            for metric in METRICS:
                row = lookup[(baseline, setting, metric)]
                values.append("%+.2f [%+.2f, %+.2f]" % (row["difference"], row["ci_low"], row["ci_high"]))
        lines.append("TAVEN $-$ " + baseline.upper() + " & " + " & ".join(values) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    Path(path).write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Paired image-cluster bootstrap for POPE.")
    parser.add_argument("--input", default="/share/m2v_intern/huangwenwang03/benchmarks/pope_ci_llava15")
    parser.add_argument("--output")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--resamples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--io-workers", type=int, default=32)
    parser.add_argument("--allow-smoke", action="store_true")
    args = parser.parse_args()
    if "taven" not in args.methods or len(args.methods) < 2:
        parser.error("--methods must include taven and at least one baseline")
    if len(args.methods) != len(set(args.methods)):
        parser.error("--methods must not contain duplicates")
    if args.resamples < 1:
        parser.error("--resamples must be positive")
    if args.io_workers < 1:
        parser.error("--io-workers must be positive")
    root = Path(args.input).resolve()
    output = Path(args.output).resolve() if args.output else root / "bootstrap"
    output.mkdir(parents=True, exist_ok=True)
    config = json.loads((root / "config.json").read_text())
    samples = config["samples"]
    if len(samples) != 9000 and not args.allow_smoke:
        raise ValueError("Formal POPE inference must contain 9000 samples; use --allow-smoke only for tests")

    predictions = {}
    for method_index, method in enumerate(args.methods, 1):
        started = time.monotonic()
        print(
            "LOADING method=%s index=%d/%d records=%d"
            % (method, method_index, len(args.methods), len(samples)),
            flush=True,
        )
        def read_prediction(sample):
            path = record_path(root, method, sample["question_id"])
            if not valid_record(path, config["fingerprint"], sample["question_id"]):
                raise ValueError("Missing or invalid record: " + str(path))
            record = json.loads(path.read_text())
            for key in ("image", "category", "label"):
                if record[key] != sample[key]:
                    raise ValueError("Record metadata mismatch: %s (%s)" % (path, key))
            return classify_answer(record["text"])

        values = []
        with ThreadPoolExecutor(max_workers=args.io_workers) as executor:
            loaded = executor.map(read_prediction, samples)
            for sample_index, prediction in enumerate(loaded, 1):
                values.append(prediction)
                if sample_index % 1000 == 0:
                    print(
                        "PROGRESS method=%s loaded=%d/%d elapsed_s=%.1f"
                        % (method, sample_index, len(samples), time.monotonic() - started),
                        flush=True,
                    )
        predictions[method] = values
        print(
            "LOADED method=%s records=%d elapsed_s=%.1f"
            % (method, len(values), time.monotonic() - started),
            flush=True,
        )

    images, labels, arranged = arrange_by_image(samples, predictions)
    if len(images) != 500 and not args.allow_smoke:
        raise ValueError("Formal POPE inference must contain 500 image clusters")
    points = {}
    distributions = {}
    score_rows = []
    for method in args.methods:
        print(
            "BOOTSTRAP method=%s resamples=%d seed=%d"
            % (method, args.resamples, args.seed),
            flush=True,
        )
        points[method], distributions[method] = calculate(
            labels, arranged[method], args.resamples, args.seed
        )
        low, high = interval(distributions[method])
        for setting_id, setting in enumerate(SETTINGS):
            for metric_id, metric in enumerate(METRICS):
                score_rows.append(
                    {
                        "method": method,
                        "setting": setting,
                        "metric": metric,
                        "estimate": float(points[method][setting_id, metric_id]),
                        "ci_low": float(low[setting_id, metric_id]),
                        "ci_high": float(high[setting_id, metric_id]),
                    }
                )

    difference_rows = []
    for baseline in args.methods:
        if baseline == "taven":
            continue
        difference = distributions["taven"] - distributions[baseline]
        low, high = interval(difference)
        estimate = points["taven"] - points[baseline]
        for setting_id, setting in enumerate(SETTINGS):
            for metric_id, metric in enumerate(METRICS):
                difference_rows.append(
                    {
                        "baseline": baseline,
                        "setting": setting,
                        "metric": metric,
                        "difference": float(estimate[setting_id, metric_id]),
                        "ci_low": float(low[setting_id, metric_id]),
                        "ci_high": float(high[setting_id, metric_id]),
                    }
                )

    old_rows = []
    for method in args.methods:
        if method not in TABLE2:
            continue
        flat_new = points[method].reshape(-1)
        for index, (setting, metric) in enumerate(
            (pair for setting in SETTINGS for pair in ((setting, "accuracy"), (setting, "f1")))
        ):
            old_rows.append(
                {
                    "method": method,
                    "setting": setting,
                    "metric": metric,
                    "table2": TABLE2[method][index],
                    "rerun": float(flat_new[index]),
                    "rerun_minus_table2": float(flat_new[index] - TABLE2[method][index]),
                }
            )

    write_csv(output / "scores.csv", score_rows)
    write_csv(output / "differences.csv", difference_rows)
    write_csv(output / "comparison_to_table2.csv", old_rows)
    write_latex_scores(output / "scores.tex", score_rows, args.methods)
    write_latex_differences(output / "differences.tex", difference_rows)
    result = {
        "protocol": {
            "resampling_unit": "COCO image cluster",
            "image_clusters": len(images),
            "resamples": args.resamples,
            "seed": args.seed,
            "confidence_interval": "two-sided 95% percentile",
            "difference": "TAVEN minus baseline, percentage points",
            "multiple_comparison_correction": False,
            "taven_parameters": config["parameters"]["taven"],
        },
        "scores": score_rows,
        "differences": difference_rows,
    }
    atomic_json(output / "results.json", result)
    print("WROTE", output)
    print("comparisons", len(difference_rows), "score intervals", len(score_rows))


if __name__ == "__main__":
    main()
