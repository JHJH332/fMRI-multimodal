import torch
from sklearn.metrics import accuracy_score, f1_score


def run_epoch(model, loader, optimizer, criterion, device, modalities, sentiment, train: bool):
    model.train() if train else model.eval()

    preds, labels = [], []
    total_loss = 0.0
    total_n = 0

    for batch in loader:
        x = {m: batch[m].to(device) for m in modalities}
        y = batch["label"].to(device)

        if train:
            optimizer.zero_grad()

        logits = model(x, sentiment)
        loss = criterion(logits, y)

        if train:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        bs = int(y.size(0))
        total_loss += float(loss.item()) * bs
        total_n += bs

        preds += logits.argmax(1).detach().cpu().tolist()
        labels += y.detach().cpu().tolist()

    avg_loss = total_loss / max(1, total_n)
    acc = accuracy_score(labels, preds) if len(labels) else 0.0
    f1 = f1_score(labels, preds, average="weighted") if len(labels) else 0.0
    return avg_loss, acc, f1
