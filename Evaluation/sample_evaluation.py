import os
import sys
import torch
import argparse
import numpy as np
import torch.nn.functional as F
from collections import defaultdict
from sklearn.metrics import confusion_matrix, accuracy_score

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.Classifier import AudioClassifier

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def resize_spec(x, target_hw=(128, 44)):
    if x.dim() == 3:
        x = x.unsqueeze(0)
    x = F.interpolate(
        x,
        size=target_hw,
        mode="bilinear",
        align_corners=False,
    )
    return x


def load_classifier(path):
    model = AudioClassifier(num_classes=10, learning_rate=1e-3)
    state = torch.load(path, map_location="cpu")
    model.load_state_dict(state, strict=False)
    model.eval().to(DEVICE)
    return model


def iter_generated(root="Generation"):
    for dataset in os.listdir(root):
        dpath = os.path.join(root, dataset)
        if not os.path.isdir(dpath):
            continue

        for mode in ["cond", "uncond"]:
            mpath = os.path.join(dpath, mode)
            if not os.path.isdir(mpath):
                continue

            for digit_dir in os.listdir(mpath):
                full_dir = os.path.join(mpath, digit_dir)
                if not os.path.isdir(full_dir):
                    continue

                for f in os.listdir(full_dir):
                    if f.endswith(".pt"):
                        item = torch.load(os.path.join(full_dir, f), map_location="cpu")
                        yield (
                            item["spectrogram"],
                            int(item["target_digit"]),
                            item["dataset"],
                            item["mode"],
                        )


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen_root", default="Generation")
    ap.add_argument("--classifier_pt", default="models/audio_classifier.pt")
    args = ap.parse_args()

    clf = load_classifier(args.classifier_pt)

    results = defaultdict(list)
    y_true_all, y_pred_all = [], []

    samples = list(iter_generated(args.gen_root))
    if len(samples) == 0:
        raise RuntimeError("No generated samples found")

    for spec, true_digit, dataset, mode in samples:
        x = resize_spec(spec.float(), target_hw=(128, 44)).to(DEVICE)
        pred = clf(x).argmax(dim=1).item()

        results[(dataset, mode)].append((true_digit, pred))
        y_true_all.append(true_digit)
        y_pred_all.append(pred)

    print("\n========== EVALUATION RESULTS ==========\n")

    table = {}

    for (dataset, mode), pairs in sorted(results.items()):
        y_true = np.array([p[0] for p in pairs])
        y_pred = np.array([p[1] for p in pairs])

        acc = accuracy_score(y_true, y_pred)
        cm = confusion_matrix(y_true, y_pred)

        table[(dataset, mode)] = acc

        print(f"{dataset} | {mode}")
        print(f"Accuracy: {acc:.4f}")
        print("Confusion matrix:")
        print(cm)
        print()

    print("=== COND vs UNCOND SUMMARY ===")
    print("Dataset     | Cond Acc | Uncond Acc")
    print("-----------------------------------")
    for ds in ["full60", "mixed23", "german40"]:
        c = table.get((ds, "cond"), 0.0)
        u = table.get((ds, "uncond"), 0.0)
        print(f"{ds:<11} | {c:.3f}    | {u:.3f}")

    print("\n=== OVERALL ===")
    print(f"Overall accuracy: {accuracy_score(y_true_all, y_pred_all):.4f}")


if __name__ == "__main__":
    main()
