import torch


def train_one_epoch(model, loader, optimizer, criterion, device, scaler, frozen_features=False):
    model.train()
    if frozen_features:
        model.features.eval()
    running_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device.type, enabled=device.type == "cuda"):
            outputs = model(images)
            loss = criterion(outputs, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        running_loss += loss.item() * labels.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += labels.size(0)
    return running_loss / total, 100.0 * correct / total


def evaluate(model, loader, criterion, device, num_classes):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    matrix = torch.zeros((num_classes, num_classes), dtype=torch.int64)
    with torch.inference_mode():
        for images, labels in loader:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            with torch.amp.autocast(device.type, enabled=device.type == "cuda"):
                outputs = model(images)
                loss = criterion(outputs, labels)
            predicted = outputs.argmax(1)
            running_loss += loss.item() * labels.size(0)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
            indices = (labels * num_classes + predicted).cpu()
            matrix += torch.bincount(indices, minlength=num_classes**2).reshape(num_classes, num_classes)
    return running_loss / total, 100.0 * correct / total, matrix, _compute_metrics(matrix, num_classes)


def _compute_metrics(matrix, num_classes):
    metrics = {}
    for index in range(num_classes):
        tp = matrix[index, index].item()
        support = matrix[index].sum().item()
        predicted = matrix[:, index].sum().item()
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        metrics[index] = dict(precision=precision, recall=recall, f1=f1, support=support)
    return metrics
