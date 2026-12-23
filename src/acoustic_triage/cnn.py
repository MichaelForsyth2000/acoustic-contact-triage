"""A small convolutional network and a training loop that never peeks at the test ships."""
import copy

import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn

from acoustic_triage.data import CLASSES
from acoustic_triage.splits import split_groups


def pick_device():
    if torch.backends.mps.is_available():  # the Mac's graphics chip
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def block(channels_in, channels_out):
    return nn.Sequential(
        nn.Conv2d(channels_in, channels_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(channels_out),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class SmallCNN(nn.Module):
    """Four blocks that look for patterns, then one layer that names the class."""

    def __init__(self, n_classes=len(CLASSES)):
        super().__init__()
        self.blocks = nn.Sequential(block(1, 24), block(24, 48), block(48, 96), block(96, 128))
        self.name_it = nn.Sequential(nn.Dropout(0.4), nn.Linear(128 * 5, n_classes))

    def embed(self, pictures):
        """A 640-number summary of each clip: averaged over time, kept in 5 pitch regions."""
        found = self.blocks(pictures).mean(dim=3)
        return found.flatten(1)

    def forward(self, pictures):
        return self.name_it(self.embed(pictures))


def hide_parts(pictures):
    """Blank out a random strip of pitch and of time, so no single detail is enough."""
    pictures = pictures.clone()
    bands, frames = pictures.shape[2:]
    for i in range(len(pictures)):
        height, width = np.random.randint(0, 13), np.random.randint(0, 16)
        top, left = np.random.randint(0, bands - height), np.random.randint(0, frames - width)
        pictures[i, :, top : top + height] = 0
        pictures[i, :, :, left : left + width] = 0
    return pictures


def predict(model, pictures, device, batch=512):
    """Class probabilities for each picture."""
    model.eval()
    with torch.no_grad():
        parts = [
            torch.softmax(model(pictures[i : i + batch].to(device)), dim=1).cpu()
            for i in range(0, len(pictures), batch)
        ]
    return torch.cat(parts).numpy()


def held_back(table, train, split, seed):
    """Take a tenth of the training clips to decide when to stop, split the same way."""
    rows = table.iloc[train]
    groups = np.arange(len(rows)) if split == "random clip" else split_groups(rows, split)
    folds = StratifiedGroupKFold(10, shuffle=True, random_state=seed)
    learn, check = next(folds.split(np.zeros(len(rows)), rows["label"], groups))
    return train[learn], train[check]


def train_cnn(pictures, table, train, split, epochs=25, blend=0.0, batch=64, seed=0, device=None):
    """Train on most of `train`, keep the version that did best on the held-back part.

    Every epoch is run, because the learning rate rises and then falls, and the
    falling half is where most of the gain comes. `blend` above 0 mixes pairs of
    clips and their answers (mixup), which makes memorising single clips harder.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = device or pick_device()
    answers = torch.tensor(table["label"].map(CLASSES.index).to_numpy())
    learn, check = held_back(table, train, split, seed)

    model = SmallCNN().to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    steps = epochs * int(np.ceil(len(learn) / batch))
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=2e-3, total_steps=steps)
    loss_of = nn.CrossEntropyLoss(label_smoothing=0.1)

    best_loss, best_model, history = np.inf, None, []
    for epoch in range(1, epochs + 1):
        model.train()
        order = np.random.permutation(learn)
        for i in range(0, len(order), batch):
            rows = order[i : i + batch]
            batch_in, truth = hide_parts(pictures[rows]).to(device), answers[rows].to(device)
            if blend > 0:
                share = float(np.random.beta(blend, blend))
                other = torch.randperm(len(rows), device=device)
                guess = model(share * batch_in + (1 - share) * batch_in[other])
                loss = share * loss_of(guess, truth) + (1 - share) * loss_of(guess, truth[other])
            else:
                loss = loss_of(model(batch_in), truth)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            schedule.step()

        chance = predict(model, pictures[check], device)
        truth = answers[check].numpy()
        check_loss = -np.log(chance[np.arange(len(check)), truth] + 1e-9).mean()
        history.append((epoch, check_loss, (chance.argmax(1) == truth).mean()))
        if check_loss < best_loss:
            best_loss, best_model = check_loss, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_model)
    return model, history
