import os, glob, json, sys, math
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc

# ======= CONFIG =======
ROOT = "dataset/embeddings"
CLASSES = ["dog", "ambient"]     # 0=dog, 1=ambient
BATCH_SIZE = 256
LR = 1e-3
EPOCHS = 50
PATIENCE = 7                     # early stopping
WEIGHT_DECAY = 1e-4
MODEL_PATH = "bark_mlp_gpu.pt"
LABELS_PATH = "labels.json"
DEVICE = "cuda"

# ======= ANSI colors =======
C = {
    "h":"\033[95m", "b":"\033[94m", "g":"\033[92m", "y":"\033[93m",
    "r":"\033[91m", "e":"\033[0m",  "bold":"\033[1m"
}

def cfmt(s, color="g"): return f"{C[color]}{s}{C['e']}"

# ======= DATA =======
def to_1d_tensor(obj):
    if isinstance(obj, dict):
        for k in ("embedding","emb","features","feat","x"):
            if k in obj: obj = obj[k]; break
    if isinstance(obj, torch.Tensor):
        t = obj.detach()
    elif isinstance(obj, (list, tuple, np.ndarray)):
        t = torch.as_tensor(obj)
    else:
        raise ValueError(f"Unsupported type: {type(obj)}")
    t = t.squeeze()
    if t.ndim == 2:  # (T, D)
        t = t.mean(dim=0)
    if t.ndim != 1:
        raise ValueError(f"Bad shape: {tuple(t.shape)} (need 1D or 2D T×D)")
    return t.float()

class EmbeddingFolder(Dataset):
    def __init__(self, split_dir, classes):
        self.classes = classes
        self.samples = []
        for label, cls in enumerate(classes):
            files = sorted(glob.glob(os.path.join(split_dir, cls, "*.pt")))
            for f in files:
                self.samples.append((f, label))
        if not self.samples:
            raise RuntimeError(f"No files in {split_dir}")

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        fp, label = self.samples[idx]
        obj = torch.load(fp, map_location="cpu")
        x = to_1d_tensor(obj)
        return x, torch.tensor(label, dtype=torch.long), fp  # anche path

def load_split(root, split):
    ds = EmbeddingFolder(os.path.join(root, split), CLASSES)
    x0, _, _ = ds[0]
    return ds, x0.numel()

class MLP(nn.Module):
    def __init__(self, in_dim, num_classes=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, 512), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(512, 128),   nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, num_classes)
        )
    def forward(self, x): return self.net(x)

def eval_loop(model, loader, criterion, device):
    model.eval()
    tot_loss, tot_n = 0.0, 0
    all_logits, all_y, all_paths = [], [], []
    with torch.no_grad():
        for xb, yb, paths in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = criterion(logits, yb)
            tot_loss += loss.item() * xb.size(0)
            tot_n += xb.size(0)
            all_logits.append(logits.cpu())
            all_y.append(yb.cpu())
            all_paths.extend(paths)
    loss = tot_loss / max(1, tot_n)
    logits = torch.cat(all_logits)
    y_true = torch.cat(all_y).numpy()
    y_pred = logits.argmax(1).numpy()
    probs = torch.softmax(logits, dim=1).numpy()
    acc = (y_pred == y_true).mean()
    return loss, acc, y_true, y_pred, probs, all_paths

def suggest_threshold(y_true, y_score, pos_label=0):
    # Youden's J for best threshold on ROC
    fpr, tpr, thr = roc_curve(y_true, y_score, pos_label=pos_label)
    j = tpr - fpr
    i = np.argmax(j)
    return thr[i], fpr[i], tpr[i], auc(fpr, tpr)

def bar(n, tot, width=30):
    filled = int(width * n / max(1, tot))
    return "[" + "█"*filled + "·"*(width-filled) + f"] {n}/{tot}"

def print_cm(cm, labels):
    print(cfmt("Confusion matrix (rows=true, cols=pred)", "b"))
    header = "        " + "  ".join(f"{l:>8}" for l in labels)
    print(header)
    for i, row in enumerate(cm):
        print(f"{labels[i]:>8} " + "  ".join(f"{v:8d}" for v in row))

if __name__ == "__main__":
    print(f"{C['bold']}Device:{C['e']} {cfmt(DEVICE, 'y')}")
    train_ds, emb_dim = load_split(ROOT, "train")
    val_ds, _ = load_split(ROOT, "validation")
    test_ds, _ = load_split(ROOT, "test")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

    model = MLP(emb_dim, num_classes=2).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optim = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    best_val_loss = float("inf")
    best_epoch = -1
    patience = 0

    for epoch in range(1, EPOCHS+1):
        # ---- Train
        model.train()
        tr_loss, tr_correct, tr_total = 0.0, 0, 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch:03d}/{EPOCHS} • train", ncols=100)
        for xb, yb, _ in pbar:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optim.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optim.step()
            tr_loss += loss.item() * xb.size(0)
            tr_correct += (logits.argmax(1) == yb).sum().item()
            tr_total += xb.size(0)
            pbar.set_postfix(loss=f"{tr_loss/tr_total:.4f}", acc=f"{tr_correct/tr_total:.3f}")
        tr_loss /= tr_total
        tr_acc = tr_correct / tr_total

        # ---- Validation
        val_loss, val_acc, y_true, y_pred, probs, _ = eval_loop(model, val_loader, criterion, DEVICE)
        cm = confusion_matrix(y_true, y_pred)
        # ROC per classe positiva = dog (0)
        th, fpr_b, tpr_b, roc_auc = suggest_threshold(y_true, probs[:,0], pos_label=0)

        print(
            f"Epoch {epoch:03d} | "
            f"train {cfmt(f'loss {tr_loss:.4f} acc {tr_acc:.3f}','g')} | "
            f"val {cfmt(f'loss {val_loss:.4f} acc {val_acc:.3f}','y')} | "
            f"ROC-AUC(dog) {cfmt(f'{roc_auc:.3f}','b')} | "
            f"soglia consigliata dog≈ {cfmt(f'{th:.3f}','h')}"
        )
        print_cm(cm, CLASSES)

        # ---- Early stopping
        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_epoch = epoch
            patience = 0
            torch.save({"model": model.state_dict(),
                        "emb_dim": emb_dim,
                        "classes": CLASSES}, MODEL_PATH)
            # torch.save(model.state_dict(), MODEL_PATH)
        else:
            patience += 1
            if patience >= PATIENCE:
                print(cfmt("Early stopping: nessun miglioramento su validation.", "r"))
                break

    print(cfmt(f"\nBest epoch: {best_epoch} | best val loss: {best_val_loss:.4f}", "g"))

    # ======= TEST =======
    ckpt = torch.load(MODEL_PATH, map_location=DEVICE if hasattr(torch, "compile") else None)
    model.load_state_dict(ckpt["model"])
    model.eval()
    test_loss, test_acc, y_true, y_pred, probs, paths = eval_loop(model, test_loader, criterion, DEVICE)
    print(cfmt("\n=== TEST REPORT ===", "bold"))
    print(f"loss {test_loss:.4f} | acc {test_acc:.3f}")
    print(classification_report(y_true, y_pred, target_names=CLASSES, digits=3))
    print_cm(confusion_matrix(y_true, y_pred), CLASSES)

    # Top errori (più sicuri ma sbagliati)
    errs = []
    for i, (yt, yp) in enumerate(zip(y_true, y_pred)):
        if yt != yp:
            p = probs[i][yp]
            errs.append((p, paths[i], yt, yp))
    errs.sort(reverse=True)
    if errs:
        print(cfmt("\nEsempi sbagliati più 'sicuri' (controlla questi):", "r"))
        for p, fp, yt, yp in errs[:10]:
            print(f"- {os.path.basename(fp)}  true={CLASSES[yt]} pred={CLASSES[yp]}  conf={p:.3f}")

    # Salva mapping classi
    with open(LABELS_PATH, "w") as f:
        json.dump({"class_order": CLASSES}, f, indent=2)

    print(cfmt(f"\nModel saved to {MODEL_PATH}", "g"))
    print(cfmt(f"Labels saved to {LABELS_PATH}", "g"))
