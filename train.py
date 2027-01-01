"""CPU-friendly transfer learning for Smilo."""
from copy import copy
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset, TensorDataset

from dataset import load_datasets, partition
from model import EmotionPredictor, MOBILE_TRANSFORM, mobile_model


@torch.no_grad()
def extract(net, dataset, device, augment=False):
    net.eval()
    xs, ys = [], []
    for i, (images, labels) in enumerate(DataLoader(dataset, batch_size=64)):
        images = images.to(device)
        views = (images, images.flip(3)) if augment else (images,)
        for view in views:
            xs.append(net.avgpool(net.features(view)).flatten(1).cpu())
            ys.append(labels)
        if i % 50 == 0:
            print(f"Extracted {min((i+1)*64, len(dataset))}/{len(dataset)}", flush=True)
    return TensorDataset(torch.cat(xs), torch.cat(ys))


def prepare(root, out, device):
    train, held = load_datasets(root, MOBILE_TRANSFORM)
    validation, test = partition(held)
    print("Train, validation, test:", len(train), len(validation), len(test), flush=True)
    manifest = {"train": [p for p, _ in train.samples],
                "validation": [held.samples[i][0] for i in validation.indices],
                "test": [held.samples[i][0] for i in test.indices]}
    (out / "splits.json").write_text(json.dumps(manifest, indent=2))
    net = mobile_model(len(train.classes), pretrained=True).to(device)
    training = extract(net, train, device, augment=True)
    valid = extract(net, validation, device)
    return net, train.classes, training, valid, test


def metrics(actual, predicted, classes):
    n = len(classes)
    matrix = torch.bincount(actual * n + predicted, minlength=n*n).reshape(n, n)
    support = matrix.sum(1)
    hits = matrix.diag()
    recall = hits / support.clamp_min(1)
    f1 = 2 * hits / (support + matrix.sum(0)).clamp_min(1)
    return {"accuracy": (hits.sum() / matrix.sum()).item(),
            "macro_f1": f1.mean().item(),
            "recall": dict(zip(classes, recall.tolist())),
            "confusion_matrix": matrix.tolist()}


@torch.inference_mode()
def evaluate(model, dataset, device, classes):
    model.eval()
    actual, predicted = [], []
    for x, y in DataLoader(dataset, batch_size=64):
        actual.append(y)
        predicted.append(model(x.to(device)).argmax(1).cpu())
    return metrics(torch.cat(actual), torch.cat(predicted), classes)


def fit(net, classes, train, validation, out, device, epochs=30, patience=6):
    torch.manual_seed(42)
    counts = torch.bincount(train.tensors[1], minlength=len(classes))
    if not counts.all() or epochs < 1 or patience < 1:
        raise ValueError("Need all classes and positive epochs and patience")
    weights = (counts.float().mean() / counts).sqrt()
    criterion = nn.CrossEntropyLoss(weight=weights.to(device))
    head = net.classifier
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.002)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.4, patience=2, threshold=0)
    best, stale, history = -1, 0, []
    x, y = train.tensors
    for epoch in range(1, epochs+1):
        head.train()
        total, denominator = 0., 0.
        lr = optimizer.param_groups[0]["lr"]
        for idx in torch.randperm(len(y)).split(256):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(head(x[idx].to(device)), y[idx].to(device))
            loss.backward()
            optimizer.step()
            batch_weight = weights[y[idx]].sum().item()
            total += loss.item() * batch_weight
            denominator += batch_weight
        report = evaluate(head, validation, device, classes)
        score = report["macro_f1"]
        history.append(dict(epoch=epoch, loss=total/denominator, lr=lr, **report))
        print(f"Epoch {epoch}: loss={total/denominator:.4f} "
              f"accuracy={report['accuracy']:.4f} macro F1={score:.4f} lr={lr:g}", flush=True)
        scheduler.step(score)
        if score > best:
            best, stale = score, 0
            torch.save({"classes": classes, "state": net.state_dict(), "epoch": epoch},
                       out / "best.pt")
        else:
            stale += 1
        if stale >= patience:
            break
    (out / "history.json").write_text(json.dumps(history, indent=2))
    saved = torch.load(out / "best.pt", weights_only=True, map_location=device)
    net.load_state_dict(saved["state"])
    net.eval()
    return history[saved["epoch"]-1]


def compare(net, classes, best, test, out):
    result = {"classes": classes, "best_validation": best,
              "test": evaluate(net, test, next(net.parameters()).device, classes)}
    # Use exactly the same held-out files with the original preprocessing.
    baseline = EmotionPredictor(checkpoint='')
    if baseline.classes == classes:
        original = copy(test.dataset)
        original.transform = baseline.transform
        result["baseline_test"] = evaluate(
            baseline.model, Subset(original, test.indices), baseline.device, classes)
    (out / "metrics.json").write_text(json.dumps(result, indent=2))
    return result


def run(root="data", output="runs/mobile", epochs=30, patience=6):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    net, classes, training, valid, test = prepare(root, out, device)
    best = fit(net, classes, training, valid, out, device, epochs, patience)
    del training, valid
    result = compare(net, classes, best, test, out)
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data")
    parser.add_argument("--output", default="runs/mobile")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=6)
    run(**vars(parser.parse_args()))
