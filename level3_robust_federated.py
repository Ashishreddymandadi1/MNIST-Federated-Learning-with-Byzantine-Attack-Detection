import os
import random
from collections import OrderedDict
from typing import Dict, List, Tuple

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


class Level3CNN(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1, bias=False),
            nn.GroupNorm(num_groups=4, num_channels=32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 64, 3, padding=1, bias=False),
            nn.GroupNorm(num_groups=8, num_channels=64),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1, bias=False),
            nn.GroupNorm(num_groups=16, num_channels=128),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.head(x)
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


def params_sub(a: OrderedDict, b: OrderedDict) -> OrderedDict:
    out = OrderedDict()
    for k in a.keys():
        out[k] = a[k] - b[k]
    return out


def params_add_scaled(a: OrderedDict, b: OrderedDict, alpha: float):
    for k in a.keys():
        a[k] = a[k] + alpha * b[k]


def flatten_params(p: OrderedDict) -> torch.Tensor:
    return torch.cat([v.flatten() for v in p.values()])


def cosine_similarity(a: OrderedDict, b: OrderedDict) -> float:
    fa, fb = flatten_params(a), flatten_params(b)
    denom = (fa.norm() * fb.norm()).item()
    if denom == 0:
        return 0.0
    return float(torch.dot(fa, fb).item() / denom)


def client_update(model: nn.Module, optimizer: torch.optim.Optimizer, loader: DataLoader, device: torch.device, epochs: int = 1) -> OrderedDict:
    model.train()
    for _ in range(epochs):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()
    return get_params(model)


def detect_malicious(updates: Dict[int, OrderedDict], sim_threshold: float = 0.5) -> List[int]:
    # Compute mean update and similarity per client
    upd_list = list(updates.values())
    mean_update = OrderedDict((k, sum([u[k] for u in upd_list]) / len(upd_list)) for k in upd_list[0].keys())
    sims: Dict[int, float] = {}
    for cid, upd in updates.items():
        sims[cid] = cosine_similarity(upd, mean_update)
    suspects = [cid for cid, s in sims.items() if s < sim_threshold]
    return suspects


def reputation_weighted_aggregate(global_params: OrderedDict, updates: Dict[int, OrderedDict], reputations: Dict[int, float]) -> OrderedDict:
    total_rep = sum(reputations.values())
    if total_rep <= 0:
        total_rep = 1.0
    agg = OrderedDict((k, torch.zeros_like(v)) for k, v in global_params.items())
    for cid, upd in updates.items():
        w = reputations[cid] / total_rep
        params_add_scaled(agg, upd, w)
    new_params = OrderedDict((k, global_params[k] + agg[k]) for k in global_params.keys())
    return new_params


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[float, float]:
    model.eval()
    total, correct, total_loss = 0, 0, 0.0
    for x, y in loader:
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
    MALICIOUS_CLIENT = 7
    MALICIOUS_START_ROUND = 3
    SIM_THRESHOLD = 0.5
    REP_ALPHA = 0.9  # EMA factor
    SAVE_DIR = './runs_mnist_privacy_federated'
    os.makedirs(SAVE_DIR, exist_ok=True)

    device = get_device()
    print('Using device:', device)

    # Data
    train_ds = datasets.MNIST('./mnist', train=True, transform=get_transforms(), download=True)
    test_ds = datasets.MNIST('./mnist', train=False, transform=get_transforms(), download=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

    # Clients (IID)
    client_indices = create_clients_iid(train_ds, NUM_CLIENTS)
    client_loaders = []
    for idxs in client_indices:
        subset = Subset(train_ds, idxs)
        client_loaders.append(DataLoader(subset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True))

    # Global model and reputations
    global_model = Level3CNN().to(device)
    global_params = get_params(global_model)
    reputations: Dict[int, float] = {cid: 1.0 for cid in range(NUM_CLIENTS)}

    acc_hist, loss_hist, suspects_hist = [], [], []
    for r in range(1, ROUNDS + 1):
        # Local updates
        updates: Dict[int, OrderedDict] = {}
        base_params = global_params
        for cid, loader in enumerate(client_loaders):
            local_model = Level3CNN().to(device)
            set_params(local_model, base_params)
            optimizer = torch.optim.Adam(local_model.parameters(), lr=LR_LOCAL)
            end_params = client_update(local_model, optimizer, loader, device, epochs=LOCAL_EPOCHS)
            delta = params_sub(end_params, base_params)  # client - global

            # Inject malicious behavior
            if r >= MALICIOUS_START_ROUND and cid == MALICIOUS_CLIENT:
                for k in delta.keys():
                    delta[k] = torch.randn_like(delta[k])
            updates[cid] = delta

        # Detect suspects
        suspects = detect_malicious(updates, sim_threshold=SIM_THRESHOLD)
        suspects_hist.append((r, suspects))

        # Update reputations (EMA of similarity against mean)
        upd_list = list(updates.values())
        mean_update = OrderedDict((k, sum([u[k] for u in upd_list]) / len(upd_list)) for k in upd_list[0].keys())
        for cid, upd in updates.items():
            sim = cosine_similarity(upd, mean_update)
            reputations[cid] = REP_ALPHA * reputations[cid] + (1 - REP_ALPHA) * max(sim, 0.0)

        # Zero-out reputation for suspects this round to exclude them
        for cid in suspects:
            reputations[cid] = max(0.0, reputations[cid] * 0.5)

        # Aggregate with reputation weights
        global_params = reputation_weighted_aggregate(global_params, updates, reputations)
        set_params(global_model, global_params)

        tl, ta = evaluate(global_model, test_loader, device)
        loss_hist.append(tl)
        acc_hist.append(ta)
        print(f'Round {r}/{ROUNDS}: test_acc={ta:.4f} loss={tl:.4f} suspects={suspects}')

    # Save simple metrics
    try:
        import json
        with open(os.path.join(SAVE_DIR, 'level3_robust_metrics.json'), 'w') as f:
            json.dump({'test_acc': acc_hist, 'test_loss': loss_hist, 'suspects': suspects_hist}, f)
    except Exception as e:
        print('Failed to save metrics:', e)


if __name__ == '__main__':
    main()


