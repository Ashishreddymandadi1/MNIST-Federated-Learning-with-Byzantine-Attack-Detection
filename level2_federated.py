import os
import random
from collections import OrderedDict
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


SEED = 42
random.seed(SEED)
torch.manual_seed(SEED)


def get_device() -> torch.device:
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def get_transforms():
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])


class Level2CNN(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 7 * 7, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.classifier(x)
        return x


def create_clients_iid(dataset, num_clients: int = 10) -> List[List[int]]:
    indices = list(range(len(dataset)))
    random.shuffle(indices)
    size = len(indices) // num_clients
    client_indices = []
    for i in range(num_clients):
        start, end = i * size, (i + 1) * size if i < num_clients - 1 else len(indices)
        client_indices.append(indices[start:end])
    return client_indices


def get_params(model: nn.Module) -> OrderedDict:
    return OrderedDict((k, v.detach().cpu().clone()) for k, v in model.state_dict().items())


def set_params(model: nn.Module, params: OrderedDict):
    model.load_state_dict(params, strict=True)


def server_aggregate(global_model: nn.Module, client_weights: List[OrderedDict]) -> nn.Module:
    new_state = OrderedDict()
    state_keys = list(global_model.state_dict().keys())
    for k in state_keys:
        stacked = torch.stack([cw[k].float() for cw in client_weights], dim=0)
        new_state[k] = stacked.mean(dim=0)
    global_model.load_state_dict(new_state, strict=True)
    return global_model


def client_update(model: nn.Module, optimizer: torch.optim.Optimizer, train_loader: DataLoader, device: torch.device, epochs: int = 1) -> OrderedDict:
    model.train()
    for _ in range(epochs):
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()
    return get_params(model)


@torch.no_grad()
def evaluate(model: nn.Module, data_loader: DataLoader, device: torch.device) -> Tuple[float, float]:
    model.eval()
    total, correct, total_loss = 0, 0, 0.0
    for x, y in data_loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = F.cross_entropy(logits, y, reduction='sum')
        total_loss += float(loss.item())
        preds = logits.argmax(dim=1)
        correct += int((preds == y).sum().item())
        total += int(x.size(0))
    return total_loss / total, correct / total


def main():
    # Config
    NUM_CLIENTS = 10
    ROUNDS = 10
    LOCAL_EPOCHS = 1
    BATCH_SIZE = 128
    LR_LOCAL = 1e-3
    SAVE_DIR = './runs_mnist_privacy_federated'
    os.makedirs(SAVE_DIR, exist_ok=True)

    device = get_device()
    print('Using device:', device)

    # Data
    train_ds = datasets.MNIST('./mnist', train=True, transform=get_transforms(), download=True)
    test_ds = datasets.MNIST('./mnist', train=False, transform=get_transforms(), download=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

    # Partition IID clients
    client_indices = create_clients_iid(train_ds, NUM_CLIENTS)
    client_loaders = []
    for idxs in client_indices:
        subset = Subset(train_ds, idxs)
        client_loaders.append(DataLoader(subset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True))

    # Global model
    global_model = Level2CNN().to(device)
    global_params = get_params(global_model)

    # Rounds
    acc_hist, loss_hist = [], []
    for r in range(1, ROUNDS + 1):
        client_params = []
        for loader in client_loaders:
            local_model = Level2CNN().to(device)
            set_params(local_model, global_params)
            optimizer = torch.optim.Adam(local_model.parameters(), lr=LR_LOCAL)
            updated = client_update(local_model, optimizer, loader, device, epochs=LOCAL_EPOCHS)
            client_params.append(updated)

        # FedAvg aggregation
        server_aggregate(global_model, client_params)
        global_params = get_params(global_model)

        tl, ta = evaluate(global_model, test_loader, device)
        loss_hist.append(tl)
        acc_hist.append(ta)
        print(f'Round {r}/{ROUNDS}: test_acc={ta:.4f} loss={tl:.4f}')

    # Save simple metrics
    try:
        import json
        with open(os.path.join(SAVE_DIR, 'level2_fedavg_metrics.json'), 'w') as f:
            json.dump({'test_acc': acc_hist, 'test_loss': loss_hist}, f)
    except Exception as e:
        print('Failed to save metrics:', e)


if __name__ == '__main__':
    main()


