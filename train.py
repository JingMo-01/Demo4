"""Train and evaluate the teaching Bayesian network directly from ddxplus-raw.zip."""

import ast
import csv
import io
import json
import math
import sys
import zipfile
from pathlib import Path

DISEASES = {
    "PSVT": "阵发性室上性心动过速",
    "Atrial fibrillation": "心房颤动",
    "Panic attack": "惊恐发作",
}
FEATURES = {
    "E_155": "心跳快、心律不齐或心悸",
    "E_164": "感觉心律非常不规则",
    "E_82": "明显头晕或濒晕",
    "E_66": "明显呼吸困难",
    "E_16": "感到焦虑",
    "E_50": "出汗明显增加",
    "E_157": "四肢及口周麻木或刺痛",
    "E_81": "有慢性焦虑史",
}
ROOT = Path(__file__).resolve().parent


def rows(archive, filename):
    with archive.open(f"ddxplus-raw/{filename}.csv") as raw:
        for row_number, row in enumerate(csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig")), 2):
            disease = row["PATHOLOGY"]
            if disease in DISEASES:
                present = set(ast.literal_eval(row["EVIDENCES"]))
                yield disease, {key: int(key in present) for key in FEATURES}, row_number


def rank(classes, evidence):
    scores = {}
    for item in classes:
        score = math.log(item["prior"])
        for key, value in evidence.items():
            probability = item["positive"][key]
            score += math.log(probability if value else 1 - probability)
        scores[item["id"]] = score
    peak = max(scores.values())
    weights = {key: math.exp(value - peak) for key, value in scores.items()}
    total = sum(weights.values())
    return sorted(((key, value / total) for key, value in weights.items()),
                  key=lambda pair: -pair[1])


def main(zip_path):
    counts = dict.fromkeys(DISEASES, 0)
    positives = {key: dict.fromkeys(FEATURES, 0) for key in DISEASES}
    with zipfile.ZipFile(zip_path) as archive:
        metadata = json.loads(archive.read("ddxplus-raw/release_evidences.json"))
        for key in FEATURES:
            if metadata[key]["data_type"] != "B" or metadata[key]["default_value"] != 0:
                raise ValueError(f"Expected binary default-zero evidence: {key}")
        for disease, evidence, _ in rows(archive, "train"):
            counts[disease] += 1
            for key, value in evidence.items():
                positives[disease][key] += value
        if not all(counts.values()):
            raise ValueError("Training data has a missing class")
        train_total = sum(counts.values())
        classes = [
            {"id": disease, "label": label, "count": counts[disease],
             "prior": (counts[disease] + 1) / (train_total + len(DISEASES)),
             "positive": {key: (value + 1) / (counts[disease] + 2)
                          for key, value in positives[disease].items()}}
            for disease, label in DISEASES.items()
        ]
        matrix = {d: dict.fromkeys(DISEASES, 0) for d in DISEASES}
        cases = {}
        for disease, evidence, line in rows(archive, "test"):
            predicted = rank(classes, evidence)[0][0]
            matrix[disease][predicted] += 1
            if disease not in cases:
                order = sorted(FEATURES, key=lambda key: -evidence[key])
                cases[disease] = {"line": line, "truth": disease, "evidence": evidence, "order": order,
                                  "trace": [rank(classes, {k: evidence[k] for k in order[:i]})
                                            for i in range(len(order) + 1)]}
    test_total = sum(sum(row.values()) for row in matrix.values())
    accuracy = sum(matrix[d][d] for d in DISEASES) / test_total
    majority = max(counts, key=counts.get)
    metrics = {
        "train": train_total, "test": test_total, "accuracy": accuracy,
        "majority": majority, "baseline": sum(matrix[majority].values()) / test_total,
        "confusion": matrix,
    }
    model = {"features": [{"id": key, "label": label} for key, label in FEATURES.items()],
             "classes": classes, "cases": list(cases.values()), "metrics": metrics}
    data = json.dumps(model, ensure_ascii=False, indent=2) + "\n"
    (ROOT / "model.js").write_text("globalThis.DDX_MODEL = " + data.rstrip() + ";\n", encoding="utf-8")
    (ROOT / "results.json").write_text(data, encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python train.py path/to/ddxplus-raw.zip")
    main(sys.argv[1])
