import os
from pathlib import Path
import pandas as pd
import numpy as np
import json
import time
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.utils import shuffle
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SEED = 42
import random
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
print(f'  Device: {DEVICE}')

class LightCNN(nn.Module):

    def __init__(self, in_channels=1, num_classes=10):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(in_channels, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2), nn.Dropout2d(0.3))
        conv_out = 64 * 3 * 3
        self.head = nn.Sequential(nn.Linear(conv_out, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.4), nn.Linear(128, num_classes))
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, img):
        x = self.conv(img)
        x = x.view(x.size(0), -1)
        return self.head(x)

class DeepCNN(nn.Module):

    def __init__(self, in_channels=1, num_classes=10):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(in_channels, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU())
        self.block1 = self._make_res_block(64, 128, stride=2)
        self.block2 = self._make_res_block(128, 256, stride=2)
        self.global_avg = nn.AdaptiveAvgPool2d(1)
        self.dropout_conv = nn.Dropout(0.4)
        self.head = nn.Sequential(nn.Linear(256, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.4), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, num_classes))
        self._init_weights()

    def _make_res_block(self, in_c, out_c, stride=1):
        return _ResBlock2d(in_c, out_c, stride)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, img):
        x = self.stem(img)
        x = self.block1(x)
        x = self.block2(x)
        x = self.global_avg(x).view(x.size(0), -1)
        x = self.dropout_conv(x)
        return self.head(x)

class _ResBlock2d(nn.Module):

    def __init__(self, in_c, out_c, stride=1):
        super().__init__()
        self.main = nn.Sequential(nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False), nn.BatchNorm2d(out_c), nn.ReLU(), nn.Conv2d(out_c, out_c, 3, padding=1, bias=False), nn.BatchNorm2d(out_c))
        self.shortcut = nn.Sequential(nn.Conv2d(in_c, out_c, 1, stride=stride, bias=False), nn.BatchNorm2d(out_c)) if stride != 1 or in_c != out_c else nn.Identity()
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.main(x) + self.shortcut(x))

class MultiScaleCNN(nn.Module):

    def __init__(self, in_channels=1, num_classes=10):
        super().__init__()
        self.branch1x1 = nn.Sequential(nn.Conv2d(in_channels, 32, 1), nn.BatchNorm2d(32), nn.ReLU())
        self.branch3x3 = nn.Sequential(nn.Conv2d(in_channels, 32, 1), nn.ReLU(), nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU())
        self.branch5x5 = nn.Sequential(nn.Conv2d(in_channels, 16, 1), nn.ReLU(), nn.Conv2d(16, 32, 5, padding=2), nn.BatchNorm2d(32), nn.ReLU())
        self.branch_pool = nn.Sequential(nn.MaxPool2d(3, stride=1, padding=1), nn.Conv2d(in_channels, 32, 1), nn.BatchNorm2d(32), nn.ReLU())
        self.conv2 = nn.Sequential(nn.Conv2d(160, 256, 3, stride=2, padding=1), nn.BatchNorm2d(256), nn.ReLU(), nn.Conv2d(256, 256, 3, stride=2, padding=1), nn.BatchNorm2d(256), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Dropout2d(0.4))
        self.head = nn.Sequential(nn.Linear(256, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.4), nn.Linear(256, num_classes))
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, img):
        b1 = self.branch1x1(img)
        b2 = self.branch3x3(img)
        b3 = self.branch5x5(img)
        b4 = self.branch_pool(img)
        x = torch.cat([b1, b2, b3, b4], dim=1)
        x = self.conv2(x).view(img.size(0), -1)
        return self.head(x)

def load_rc_data(feature_col='final_voltage_mv', label_col='label', group_col='group_idx', sample_col='sample_index', base_dir=os.environ.get('COTS_RC_RESULTS_DIR', str(Path(__file__).resolve().parents[1] / 'measured_states')), raw_dim_size=28, pulse_per_group=4, remove_invalid=False, max_missing_groups=5):
    n_groups = raw_dim_size * raw_dim_size // pulse_per_group
    print(f' Loading data | group count={n_groups}')
    CSV_PATH = os.path.join(base_dir, 'mnist_28x28_continuous_states.csv')
    if not os.path.exists(CSV_PATH):
        for f in os.listdir(base_dir):
            if f.endswith('.csv'):
                CSV_PATH = os.path.join(base_dir, f)
                print(f' Using fallback file: {CSV_PATH}')
                break
    print(f' Reading: {CSV_PATH}')
    df = pd.read_csv(CSV_PATH, encoding='utf-8')
    if remove_invalid:
        df = df[df[feature_col] >= 0].reset_index(drop=True)
    sample_groups = df.groupby([label_col, sample_col])
    feature_matrix, label_vector = ([], [])
    discarded = 0
    for (label, sample_idx), group_df in sample_groups:
        voltages = group_df.sort_values(by=group_col)[feature_col].values
        missing = n_groups - len(voltages)
        if len(voltages) > n_groups:
            voltages = voltages[:n_groups]
        elif missing > max_missing_groups:
            discarded += 1
            continue
        elif missing > 0:
            voltages = np.pad(voltages, (0, missing), constant_values=0)
        if remove_invalid and np.all(voltages <= 0):
            discarded += 1
            continue
        feature_matrix.append(voltages)
        label_vector.append(label)
    X = np.array(feature_matrix, dtype=np.float32)
    y = np.array(label_vector, dtype=np.int64)
    X, y = shuffle(X, y, random_state=42)
    print(f' Valid samples: {len(X)} | discarded: {discarded}')
    print(f' X shape: {X.shape}')
    print(f'   Samples per class: {dict(zip(*np.unique(y, return_counts=True)))}')
    return (X, y, n_groups)

def build_cnn_dataset(X_raw, y, n_groups, test_size=0.2):
    H = W = int(np.sqrt(n_groups))
    if H * W != n_groups:
        for h in range(int(np.sqrt(n_groups)), 0, -1):
            if n_groups % h == 0:
                H, W = (h, n_groups // h)
                break
    print(f" Reshaping voltage features: {n_groups}dimensions -> {H}×{W} spatial map ({('square' if H == W else 'rectangular')})")
    indices = np.arange(len(y))
    train_val_idx, test_idx = train_test_split(indices, test_size=test_size, random_state=42, stratify=y)
    train_idx, val_idx = train_test_split(train_val_idx, test_size=0.25, random_state=42, stratify=y[train_val_idx])
    scaler_X = StandardScaler()
    X_train = scaler_X.fit_transform(X_raw[train_idx])
    X_val = scaler_X.transform(X_raw[val_idx])
    X_test = scaler_X.transform(X_raw[test_idx])

    def reshape_img(arr):
        return arr.reshape(-1, 1, H, W).astype(np.float32)
    return {'X_train': reshape_img(X_train), 'y_train': y[train_idx], 'X_val': reshape_img(X_val), 'y_val': y[val_idx], 'X_test': reshape_img(X_test), 'y_test': y[test_idx], 'H': H, 'W': W, 'scaler_X': scaler_X}

def make_loader(X_img, y_np, batch_size, shuffle_flag=True):
    ds = TensorDataset(torch.from_numpy(X_img), torch.from_numpy(y_np))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle_flag, num_workers=0)

def train_epoch(model, loader, optimizer, criterion, scheduler=None):
    model.train()
    total_loss, correct, total = (0.0, 0, 0)
    for img, labels in loader:
        img, labels = (img.to(DEVICE), labels.to(DEVICE))
        optimizer.zero_grad()
        logits = model(img)
        loss = criterion(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item() * len(labels)
        correct += (logits.argmax(1) == labels).sum().item()
        total += len(labels)
    if scheduler:
        scheduler.step()
    return (total_loss / total, correct / total)

@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    preds, labels_all = ([], [])
    total_loss = 0.0
    criterion = nn.CrossEntropyLoss()
    for img, labels in loader:
        img, labels = (img.to(DEVICE), labels.to(DEVICE))
        logits = model(img)
        total_loss += criterion(logits, labels).item() * len(labels)
        preds.extend(logits.argmax(1).cpu().numpy())
        labels_all.extend(labels.cpu().numpy())
    acc = accuracy_score(labels_all, preds)
    return (total_loss / len(labels_all), acc, np.array(preds), np.array(labels_all))

def _fit_cnn(arch, train_loader, val_loader, epochs, lr, weight_decay):
    print(f'\n CNN architecture: {arch.upper()} | device: {DEVICE}')
    arch_map = {'light': LightCNN, 'deep': DeepCNN, 'multiscale': MultiScaleCNN}
    model = arch_map[arch](in_channels=1, num_classes=10).to(DEVICE)
    total_params = sum((p.numel() for p in model.parameters() if p.requires_grad))
    print(f'\n  Model: {arch.upper()} | parameters: {total_params:,}')
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    def lr_lambda(epoch):
        warmup = 10
        if epoch < warmup or epochs <= warmup:
            return min(epoch + 1, warmup) / warmup
        t = (epoch - warmup) / (epochs - warmup)
        return 0.5 * (1 + np.cos(np.pi * t))
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    best_val_acc, best_state = (0.0, None)
    patience, patience_cnt = (20, 0)
    print(f'\n  Training ({epochs}epochs, early-stopping patience={patience})')
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = train_epoch(model, train_loader, optimizer, criterion, scheduler)
        val_loss, val_acc, _, _ = evaluate(model, val_loader)
        history['train_loss'].append(tr_loss)
        history['train_acc'].append(tr_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        if best_state is None or val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_cnt = 0
        else:
            patience_cnt += 1
        if epoch % 10 == 0 or epoch == 1:
            lr_now = scheduler.get_last_lr()[0]
            print(f'  Epoch {epoch:3d}/{epochs} | Train {tr_acc:.4f} | Val {val_acc:.4f} | Best {best_val_acc:.4f} | LR={lr_now:.2e} | Time={time.time() - t0:.0f}s')
        if patience_cnt >= patience:
            print(f'\n Early stopping at epoch {epoch}, best validation accuracy={best_val_acc:.4f}')
            break
    model.load_state_dict(best_state)
    return model, float(best_val_acc), history


def _test_and_export(arch, model, best_val_acc, history, test_loader, data, save_dir):
    H, W = data['H'], data['W']
    _, test_acc, y_pred, y_true = evaluate(model, test_loader)
    conf_mat = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=[f'digit {i}' for i in range(10)], zero_division=0)
    print(f"\n{'=' * 60}")
    print(f' Test accuracy: {test_acc:.4f}')
    print(f"{'=' * 60}")
    print(report)
    label_accuracies = []
    print(' Class accuracy: ')
    for i in range(10):
        total = conf_mat[i].sum()
        acc = conf_mat[i, i] / total if total > 0 else 0.0
        label_accuracies.append(acc)
        print(f'  label {i}: {acc:.4f}({conf_mat[i, i]}/{total})')
    os.makedirs(save_dir, exist_ok=True)
    torch.save({'model_state_dict': model.state_dict(), 'arch': arch, 'H': H, 'W': W, 'best_val_acc': best_val_acc, 'test_accuracy': test_acc}, os.path.join(save_dir, f'best_cnn_{arch}.pth'))
    scaler_params = {'voltage_mean': data['scaler_X'].mean_.tolist(), 'voltage_scale': data['scaler_X'].scale_.tolist(), 'H': H, 'W': W}
    with open(os.path.join(save_dir, 'scaler_params.json'), 'w') as f:
        json.dump(scaler_params, f, indent=4)
    try:
        dummy_img = torch.randn(1, 1, H, W).to(DEVICE)
        onnx_path = os.path.join(save_dir, f'cnn_{arch}.onnx')
        torch.onnx.export(model, dummy_img, onnx_path, input_names=['voltage_map'], output_names=['logits'], dynamic_axes={'voltage_map': {0: 'batch'}, 'logits': {0: 'batch'}}, opset_version=11)
        print(f' ONNX exported: {onnx_path}')
    except Exception as e:
        print(f' ONNX export failed: {e}')
    print(f'\n Completed. Models saved to: {save_dir}')
    print(f'\n CNN ({arch}) | validation: {best_val_acc:.2%} | test: {test_acc:.2%}')
    return {'model': model, 'best_val_acc': best_val_acc, 'test_accuracy': test_acc, 'history': history, 'confusion_matrix': conf_mat, 'label_accuracies': label_accuracies}

def _run_cnns(architectures, base_dir=os.environ.get('COTS_RC_RESULTS_DIR', str(Path(__file__).resolve().parents[1] / 'measured_states')), raw_dim_size=28, pulse_per_group=4, batch_size=128, epochs=150, lr=0.001, weight_decay=0.0001, dropout_rate=0.4, test_size=0.2, save_dir=str(Path(__file__).resolve().parents[1] / 'model_exports' / 'cnn_14x14'), remove_invalid=False, max_missing_groups=5):
    X_raw, y, n_groups = load_rc_data(base_dir=base_dir, raw_dim_size=raw_dim_size, pulse_per_group=pulse_per_group, remove_invalid=remove_invalid, max_missing_groups=max_missing_groups)
    data = build_cnn_dataset(X_raw, y, n_groups, test_size=test_size)
    print(f"\n Dataset: train={len(data['y_train'])} | validation={len(data['y_val'])} | test={len(data['y_test'])}")
    train_loader = make_loader(data['X_train'], data['y_train'], batch_size, True)
    val_loader = make_loader(data['X_val'], data['y_val'], batch_size, False)

    candidates = {}
    for arch in architectures:
        candidates[arch] = _fit_cnn(arch, train_loader, val_loader, epochs, lr, weight_decay)
    ranking = sorted(candidates, key=lambda arch: candidates[arch][1], reverse=True)
    if len(ranking) > 1:
        print('\n CNN ranking by validation accuracy')
        for arch in ranking:
            print(f'  CNN-{arch:<10} {candidates[arch][1]:.2%}')
        print(f' Selected by validation accuracy: {ranking[0]}')

    test_loader = make_loader(data['X_test'], data['y_test'], batch_size, False)
    return {
        arch: _test_and_export(arch, *candidates[arch], test_loader, data, save_dir)
        for arch in ranking
    }


def train_cnn(base_dir=os.environ.get('COTS_RC_RESULTS_DIR', str(Path(__file__).resolve().parents[1] / 'measured_states')), raw_dim_size=28, pulse_per_group=4, arch='deep', batch_size=128, epochs=150, lr=0.001, weight_decay=0.0001, dropout_rate=0.4, test_size=0.2, save_dir=str(Path(__file__).resolve().parents[1] / 'model_exports' / 'cnn_14x14'), remove_invalid=False, max_missing_groups=5):
    return _run_cnns(
        (arch,), base_dir=base_dir, raw_dim_size=raw_dim_size, pulse_per_group=pulse_per_group,
        batch_size=batch_size, epochs=epochs, lr=lr, weight_decay=weight_decay,
        dropout_rate=dropout_rate, test_size=test_size, save_dir=save_dir,
        remove_invalid=remove_invalid, max_missing_groups=max_missing_groups
    )[arch]


def compare_all_cnn(base_dir=os.environ.get('COTS_RC_RESULTS_DIR', str(Path(__file__).resolve().parents[1] / 'measured_states')), epochs=120, **kwargs):
    results = _run_cnns(('light', 'deep', 'multiscale'), base_dir=base_dir, epochs=epochs, **kwargs)
    return {arch: result['best_val_acc'] for arch, result in results.items()}


if __name__ == '__main__':
    compare_all_cnn()
