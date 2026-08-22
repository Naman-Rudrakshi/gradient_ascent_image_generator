"""
Fine-tune the ImageNet backbone to recognize a new "naman" class.

Approach: a linear probe on frozen backbone features, not a full fine-tune.
The backbone (all conv/inception layers) and the original 1000-class `fc`
layer are never touched — only a new Linear(D, 1) "naman head" is trained,
which is concatenated onto the original 1000 logits (see naman_class.py's
AugmentedFC) to form a 1001-way output. This:
  - can't catastrophically forget any of the original 1000 ImageNet classes
    (their weights are literally never written to),
  - is fast and well-conditioned even with a couple hundred training images,
    since it's just logistic regression on top of a very good pretrained
    embedding,
  - calibrates the new class's logit scale against the real ImageNet logits
    by training with full 1001-way cross-entropy rather than an isolated
    binary loss, so it competes fairly in the shared softmax at inference.

Data layout: every folder under training_data/ EXCEPT training_data/not_naman/
is pooled together as positive "naman" examples — the folder names beyond
that carry no label meaning (naman_portraits/, biking/, art/, food/,
outside/, ... whatever is there). training_data/not_naman/ is the dedicated
negative class. Since we don't have ground-truth ImageNet labels for the
negatives, each one's training target is the frozen backbone's own top-1
pseudo-label for it (computed once, before the naman head exists). With
everything but the naman head frozen, cross-entropy against that
pseudo-label has only one learnable degree of freedom (the naman logit), so
the gradient simply pushes it down whenever the model assigns naman nonzero
probability on a non-naman photo — exactly the "don't fire here" signal we
want.

Outputs:
  weights/<model_name>_imagenet1000_original.pt  the untouched pretrained backbone
  weights/naman_head.pt                          the trained naman head + metadata
  metrics/naman_finetune_metrics.csv             train/test accuracy metrics
"""

import copy
import csv
import os
import random

import pillow_heif
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

pillow_heif.register_heif_opener()

from app import DEVICE, IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD, load_backbone

SEED = 42
TRAIN_FRACTION = 0.8
EPOCHS = 300
LR = 0.05
WEIGHT_DECAY = 0.03  # L2 regularization: the positive class is trained to
# 100% separability quickly, and unregularized logistic regression lets the
# weight vector grow unboundedly along the separating direction past that
# point. A small weight decay counteracts that overconfidence.

WEIGHTS_DIR = "weights"
METRICS_PATH = "metrics/naman_finetune_metrics.csv"

TRAINING_DATA_ROOT = "training_data"
NEGATIVE_FOLDER_NAME = "not_naman"
IMAGE_EXTENSIONS = {".heic", ".jpg", ".jpeg", ".png"}

PREPROCESS = transforms.Compose(
    [
        transforms.Resize(256),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
    ]
)


def list_images(folder):
    files = []
    for name in sorted(os.listdir(folder)):
        if name.startswith("."):
            continue
        if os.path.splitext(name)[1].lower() in IMAGE_EXTENSIONS:
            files.append(os.path.join(folder, name))
    return files


def gather_positive_and_negative(root, negative_folder_name):
    """Every immediate subfolder except `negative_folder_name` is pooled as
    positive; that one folder is the negative class. Folder names beyond
    that distinction carry no meaning."""
    positive, negative = [], []
    for entry in sorted(os.listdir(root)):
        folder = os.path.join(root, entry)
        if not os.path.isdir(folder) or entry.startswith("."):
            continue
        images = list_images(folder)
        if entry == negative_folder_name:
            negative.extend(images)
        else:
            positive.extend(images)
    return positive, negative


def load_image_tensor(path):
    img = Image.open(path).convert("RGB")
    return PREPROCESS(img)


def stratified_split(paths, train_fraction, seed):
    rng = random.Random(seed)
    shuffled = paths[:]
    rng.shuffle(shuffled)
    n_train = round(len(shuffled) * train_fraction)
    return shuffled[:n_train], shuffled[n_train:]


def extract_features(paths, backbone, device):
    """Runs images through the backbone (with fc temporarily replaced by
    Identity) to get [N, D] pooled features, one image at a time."""
    feats = []
    with torch.no_grad():
        for path in paths:
            tensor = load_image_tensor(path).unsqueeze(0).to(device)
            normalized = (tensor - IMAGENET_MEAN) / IMAGENET_STD
            feat = backbone(normalized)
            feats.append(feat.squeeze(0).cpu())
    return torch.stack(feats)


def summarize(split_name, naman_correct, neg_correct):
    n_naman = len(naman_correct)
    n_neg = len(neg_correct)
    tp = naman_correct.sum().item()
    fn = n_naman - tp
    tn = neg_correct.sum().item()
    fp = n_neg - tn
    total = n_naman + n_neg
    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "split": split_name,
        "n_naman": n_naman,
        "n_negative": n_neg,
        "true_positive": tp,
        "false_negative": fn,
        "true_negative": tn,
        "false_positive": fp,
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def main():
    torch.manual_seed(SEED)

    naman_paths, negative_paths = gather_positive_and_negative(TRAINING_DATA_ROOT, NEGATIVE_FOLDER_NAME)
    print(f"[train] naman (positive, pooled from all folders but '{NEGATIVE_FOLDER_NAME}'): {len(naman_paths)} images")
    print(f"[train] negative ('{NEGATIVE_FOLDER_NAME}'): {len(negative_paths)} images")

    naman_train, naman_test = stratified_split(naman_paths, TRAIN_FRACTION, SEED)
    neg_train, neg_test = stratified_split(negative_paths, TRAIN_FRACTION, SEED + 1)
    print(f"[train] naman split: {len(naman_train)} train / {len(naman_test)} test")
    print(f"[train] negative split: {len(neg_train)} train / {len(neg_test)} test")

    # Always start from a guaranteed-pristine backbone (no naman head
    # attached), independent of whatever weights/naman_head.pt already has.
    model, model_name, categories = load_backbone()
    feature_dim = model.fc.in_features

    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    old_weights_path = os.path.join(WEIGHTS_DIR, f"{model_name}_imagenet1000_original.pt")
    torch.save(
        {
            "model_name": model_name,
            "state_dict": copy.deepcopy(model.state_dict()),
            "categories": categories,
        },
        old_weights_path,
    )
    print(f"[train] saved pristine (pre-naman) backbone weights -> {old_weights_path}")

    original_fc = model.fc
    original_fc_state = copy.deepcopy(original_fc.state_dict())

    model.fc = nn.Identity()
    model.eval()

    print("[train] extracting frozen features for all images (this runs the backbone once per image)...")
    path_groups = {
        "naman_train": naman_train,
        "naman_test": naman_test,
        "neg_train": neg_train,
        "neg_test": neg_test,
    }
    feats = {k: extract_features(v, model, DEVICE) for k, v in path_groups.items()}

    model.fc = original_fc
    with torch.no_grad():
        orig_logits = {k: model.fc(v.to(DEVICE)).cpu() for k, v in feats.items()}
    pseudo_labels = {k: orig_logits[k].argmax(dim=1) for k in ("neg_train", "neg_test")}

    for k, v in pseudo_labels.items():
        names = [categories[i] for i in v.tolist()]
        print(f"[train] {k} pseudo-labels (frozen backbone's own top-1 guess for these): {names}")

    # --- train the naman head -----------------------------------------------
    naman_head = nn.Linear(feature_dim, 1).to(DEVICE)
    optimizer = torch.optim.Adam(naman_head.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    train_feats = torch.cat([feats["naman_train"], feats["neg_train"]], dim=0).to(DEVICE)
    train_orig_logits = torch.cat([orig_logits["naman_train"], orig_logits["neg_train"]], dim=0).to(DEVICE)
    naman_idx = len(categories)  # append as the 1001st class, index 1000
    train_targets = torch.cat(
        [
            torch.full((len(naman_train),), naman_idx, dtype=torch.long),
            pseudo_labels["neg_train"],
        ]
    ).to(DEVICE)

    # The positive pool (every folder but not_naman/) heavily outnumbers the
    # negative pool, so weight each example inversely to its class's size —
    # otherwise the head learns to just favor naman regardless of content.
    n_pos, n_neg = len(naman_train), len(neg_train)
    example_weights = torch.cat(
        [
            torch.full((n_pos,), 1.0),
            torch.full((n_neg,), n_pos / n_neg),
        ]
    ).to(DEVICE)
    print(f"[train] class-balancing loss weights: naman=1.0, negative={n_pos / n_neg:.2f} (n_pos={n_pos}, n_neg={n_neg})")

    for epoch in range(EPOCHS):
        optimizer.zero_grad()
        naman_logit = naman_head(train_feats)
        full_logits = torch.cat([train_orig_logits, naman_logit], dim=1)
        per_example_loss = F.cross_entropy(full_logits, train_targets, reduction="none")
        loss = (per_example_loss * example_weights).sum() / example_weights.sum()
        loss.backward()
        optimizer.step()
        if (epoch + 1) % 50 == 0 or epoch == 0:
            with torch.no_grad():
                acc = (full_logits.argmax(dim=1) == train_targets).float().mean().item()
            print(f"[train] epoch {epoch + 1}/{EPOCHS} loss={loss.item():.4f} train_acc={acc:.4f}")

    for p in naman_head.parameters():
        p.requires_grad_(False)
    naman_head.eval()

    # --- evaluate -------------------------------------------------------------
    def predict(feat_key):
        feats_t = feats[feat_key].to(DEVICE)
        orig_l = orig_logits[feat_key].to(DEVICE)
        with torch.no_grad():
            naman_logit = naman_head(feats_t)
            full_logits = torch.cat([orig_l, naman_logit], dim=1)
            preds = full_logits.argmax(dim=1)
        return (preds == naman_idx).cpu()

    naman_train_correct = predict("naman_train")
    neg_train_correct = ~predict("neg_train")
    naman_test_correct = predict("naman_test")
    neg_test_correct = ~predict("neg_test")

    train_summary = summarize("train", naman_train_correct, neg_train_correct)
    test_summary = summarize("test", naman_test_correct, neg_test_correct)

    print("[train] TRAIN metrics:", train_summary)
    print("[train] TEST metrics:", test_summary)

    os.makedirs(os.path.dirname(METRICS_PATH), exist_ok=True)
    fieldnames = list(train_summary.keys())
    with open(METRICS_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(train_summary)
        writer.writerow(test_summary)
    print(f"[train] wrote metrics -> {METRICS_PATH}")

    # --- save the new weights --------------------------------------------------
    new_weights_path = os.path.join(WEIGHTS_DIR, "naman_head.pt")
    torch.save(
        {
            "backbone_model_name": model_name,
            "feature_dim": feature_dim,
            "naman_head_state_dict": naman_head.state_dict(),
            "naman_class_index": naman_idx,
            "original_fc_state_dict": original_fc_state,
        },
        new_weights_path,
    )
    print(f"[train] saved naman head weights -> {new_weights_path}")


if __name__ == "__main__":
    main()
