import hashlib
import json
import os
from pathlib import Path


METHODS = ("greedy", "vcd", "agla", "vaf", "memvr", "ott", "taven")
CATEGORIES = ("random", "popular", "adversarial")
PARAMETERS = {
    "greedy": {},
    "vcd": {"alpha": 1.0, "beta": 0.2, "noise_step": 500},
    "agla": {"alpha": 2.0, "beta": 0.5},
    "vaf": {"enhance": 1.15, "suppress": 0.9, "layers": list(range(9, 15))},
    "memvr": {"ratio": 0.12, "threshold": 0.75, "start": 5, "end": 16},
    "ott": {"svc_ratio": 0.06, "crc_lambda": 0.1111},
    "taven": {
        "vision_weight": 1.15,
        "sup_para": 0.85,
        "enh_para": 0.25,
        "layers": list(range(9, 15)),
    },
}
ENVIRONMENTS = {
    "greedy": "agla",
    "vcd": "vcd",
    "agla": "agla",
    "vaf": "vaf",
    "memvr": "memvr",
    "ott": "OTT",
    "taven": "taven",
}


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp.%d" % os.getpid())
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))
    os.replace(temporary, path)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def load_questions(path, image_folder, limit=None):
    rows = [json.loads(line) for line in Path(path).open() if line.strip()]
    if limit is not None:
        rows = rows[:limit]
    seen = set()
    samples = []
    for position, row in enumerate(rows):
        question_id = str(row["question_id"])
        if question_id in seen:
            raise ValueError("Duplicate question_id: " + question_id)
        seen.add(question_id)
        category = row.get("category")
        if category not in CATEGORIES:
            raise ValueError("Invalid POPE category for question " + question_id)
        label = row.get("label")
        if label not in ("yes", "no"):
            raise ValueError("Invalid POPE label for question " + question_id)
        image_path = Path(image_folder) / row["image"]
        if not image_path.is_file():
            raise FileNotFoundError(str(image_path))
        samples.append(
            {
                "position": position,
                "question_id": question_id,
                "image": row["image"],
                "image_path": str(image_path.resolve()),
                "question": row["text"],
                "category": category,
                "label": label,
            }
        )
    return samples


def record_path(root, method, question_id):
    return Path(root) / "records" / method / (str(question_id) + ".json")


def valid_record(path, expected_fingerprint=None, expected_question_id=None):
    try:
        record = json.loads(Path(path).read_text())
        return (
            record.get("status") == "complete"
            and (expected_fingerprint is None or record.get("fingerprint") == expected_fingerprint)
            and (
                expected_question_id is None
                or str(record.get("question_id")) == str(expected_question_id)
            )
            and record.get("category") in CATEGORIES
            and record.get("label") in ("yes", "no")
            and isinstance(record.get("text"), str)
        )
    except (OSError, ValueError, TypeError):
        return False


def assigned(position, worker_index, worker_count):
    if worker_count <= 0 or not 0 <= worker_index < worker_count:
        raise ValueError("Invalid worker assignment")
    return position % worker_count == worker_index
