import torch


def preprocess_logits_for_metrics(logits, labels):
    if isinstance(logits, tuple):
        logits = logits[0]
    return torch.argmax(logits, dim=-1)


def compute_metrics(eval_pred):
    preds, labels = eval_pred
    preds = preds[:, :-1]
    labels = labels[:, 1:]

    ignore_index = -100
    mask = labels != ignore_index
    if mask.sum() == 0:
        return {"accuracy": 0.0}

    correct = (preds[mask] == labels[mask]).sum()
    total = mask.sum()
    acc = (correct / total).item() if hasattr(correct, "item") else float(correct / total)
    return {"accuracy": acc}