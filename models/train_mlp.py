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

class MnistRC_MLP(nn.Module):

    def __init__(self, input_dim=196, hidden_dims=None, num_classes=10, dropout_rate=0.4, use_batch_norm=True):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [512, 256, 128, 64]
        layers = []
        prev_dim = input_dim
        for i, h_dim in enumerate(hidden_dims):
            layers.append(nn.Linear(prev_dim, h_dim))
            if use_batch_norm:
                layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.ReLU())
            if i < len(hidden_dims) - 1:
                layers.append(nn.Dropout(p=dropout_rate))
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, num_classes))
        self.net = nn.Sequential(*layers)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x)

class ResBlock(nn.Module):

    def __init__(self, dim, dropout_rate=0.3):
        super().__init__()
        self.block = nn.Sequential(nn.Linear(dim, dim), nn.BatchNorm1d(dim), nn.ReLU(), nn.Dropout(p=dropout_rate), nn.Linear(dim, dim), nn.BatchNorm1d(dim))
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(x + self.block(x))

class MnistRC_ResMLP(nn.Module):

    def __init__(self, input_dim=196, hidden_dim=256, num_blocks=4, num_classes=10, dropout_rate=0.3):
        super().__init__()
        self.input_proj = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ReLU())
        self.res_blocks = nn.Sequential(*[ResBlock(hidden_dim, dropout_rate) for _ in range(num_blocks)])
        self.classifier = nn.Sequential(nn.Dropout(p=dropout_rate), nn.Linear(hidden_dim, num_classes))

    def forward(self, x):
        x = self.input_proj(x)
        x = self.res_blocks(x)
        return self.classifier(x)

def load_rc_data(feature_col='final_voltage_mv', label_col='label', group_col='group_idx', sample_col='sample_index', base_dir=os.environ.get('COTS_RC_RESULTS_DIR', str(Path(__file__).resolve().parents[1] / 'measured_states')), raw_dim_size=28, pulse_per_group=4, remove_invalid=False, max_missing_groups=5):
    total_raw_pulses = raw_dim_size * raw_dim_size
    n_groups = total_raw_pulses // pulse_per_group
    print(f' Loading data | raw pulse count={total_raw_pulses} | group count={n_groups}')
    CSV_PATH = os.path.join(base_dir, 'mnist_28x28_continuous_states.csv')
    if not os.path.exists(CSV_PATH):
        for f in os.listdir(base_dir):
            if f.endswith('.csv'):
                CSV_PATH = os.path.join(base_dir, f)
                print(f' Using fallback file: {CSV_PATH}')
                break
    print(f' Reading: {CSV_PATH}')
    df = pd.read_csv(CSV_PATH, encoding='utf-8')
    print(f' Raw record count: {len(df)} | label range: {df[label_col].min()}-{df[label_col].max()}')
    if remove_invalid:
        df = df[df[feature_col] >= 0].reset_index(drop=True)
    sample_groups = df.groupby([label_col, sample_col])
    feature_matrix, label_vector, valid_samples = ([], [], [])
    discarded = 0
    for (label, sample_idx), group_df in sample_groups:
        group_df_sorted = group_df.sort_values(by=group_col).reset_index(drop=True)
        voltages = group_df_sorted[feature_col].values
        missing = n_groups - len(voltages)
        if len(voltages) > n_groups:
            voltages = voltages[:n_groups]
        elif missing > max_missing_groups:
            discarded += 1
            continue
        elif missing > 0:
            voltages = np.pad(voltages, (0, missing), mode='constant', constant_values=0)
        if remove_invalid and np.all(voltages <= 0):
            discarded += 1
            continue
        feature_matrix.append(voltages)
        label_vector.append(label)
        valid_samples.append((label, sample_idx))
    print(f' Valid samples: {len(feature_matrix)} | discarded: {discarded}')
    X = np.array(feature_matrix, dtype=np.float32)
    y = np.array(label_vector, dtype=np.int64)
    X, y = shuffle(X, y, random_state=42)
    print(f' Final data shape: X={X.shape} | y={y.shape}')
    print(f'   Samples per class: {dict(zip(*np.unique(y, return_counts=True)))}')
    return (X, y, n_groups)

def train_epoch(model, loader, optimizer, criterion, scheduler=None):
    model.train()
    total_loss, correct, total = (0.0, 0, 0)
    for X_batch, y_batch in loader:
        X_batch, y_batch = (X_batch.to(DEVICE), y_batch.to(DEVICE))
        optimizer.zero_grad()
        logits = model(X_batch)
        loss = criterion(logits, y_batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item() * len(y_batch)
        correct += (logits.argmax(1) == y_batch).sum().item()
        total += len(y_batch)
    if scheduler:
        scheduler.step()
    return (total_loss / total, correct / total)

@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    all_preds, all_labels = ([], [])
    total_loss = 0.0
    criterion = nn.CrossEntropyLoss()
    for X_batch, y_batch in loader:
        X_batch, y_batch = (X_batch.to(DEVICE), y_batch.to(DEVICE))
        logits = model(X_batch)
        loss = criterion(logits, y_batch)
        total_loss += loss.item() * len(y_batch)
        all_preds.extend(logits.argmax(1).cpu().numpy())
        all_labels.extend(y_batch.cpu().numpy())
    acc = accuracy_score(all_labels, all_preds)
    return (total_loss / len(all_labels), acc, np.array(all_preds), np.array(all_labels))

def train_deep_model(base_dir=os.environ.get('COTS_RC_RESULTS_DIR', str(Path(__file__).resolve().parents[1] / 'measured_states')), raw_dim_size=28, pulse_per_group=4, model_arch='mlp', hidden_dims=None, hidden_dim=256, num_blocks=4, dropout_rate=0.4, batch_size=256, epochs=100, lr=0.001, weight_decay=0.0001, test_size=0.2, save_dir=str(Path(__file__).resolve().parents[1] / 'model_exports' / 'mlp'), remove_invalid=False, max_missing_groups=5):
    print('\n' + '=' * 70)
    print(f' Deep-learning classification | architecture: {model_arch.upper()} | device: {DEVICE}')
    print('=' * 70)
    X, y, n_groups = load_rc_data(base_dir=base_dir, raw_dim_size=raw_dim_size, pulse_per_group=pulse_per_group, remove_invalid=remove_invalid, max_missing_groups=max_missing_groups)
    input_dim = X.shape[1]
    X_trainval, X_test, y_trainval, y_test = train_test_split(X, y, test_size=test_size, random_state=42, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(X_trainval, y_trainval, test_size=0.25, random_state=42, stratify=y_trainval)
    print(f'\n Dataset split: train={len(X_train)} | validation={len(X_val)} | test={len(X_test)}')
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_val = scaler.transform(X_val).astype(np.float32)
    X_test = scaler.transform(X_test).astype(np.float32)

    def make_loader(X_np, y_np, shuffle_flag=True):
        ds = TensorDataset(torch.from_numpy(X_np), torch.from_numpy(y_np))
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle_flag, num_workers=0, pin_memory=False)
    train_loader = make_loader(X_train, y_train, shuffle_flag=True)
    val_loader = make_loader(X_val, y_val, shuffle_flag=False)
    test_loader = make_loader(X_test, y_test, shuffle_flag=False)
    if hidden_dims is None:
        hidden_dims = [512, 256, 128, 64]
    if model_arch == 'resmlp':
        model = MnistRC_ResMLP(input_dim=input_dim, hidden_dim=hidden_dim, num_blocks=num_blocks, num_classes=10, dropout_rate=dropout_rate)
    else:
        model = MnistRC_MLP(input_dim=input_dim, hidden_dims=hidden_dims, num_classes=10, dropout_rate=dropout_rate, use_batch_norm=True)
    model = model.to(DEVICE)
    total_params = sum((p.numel() for p in model.parameters() if p.requires_grad))
    print(f'\n  Model parameter count: {total_params:,}')
    print(model)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-05)
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    best_val_acc = 0.0
    best_model_state = None
    patience, patience_cnt = (15, 0)
    print(f'\n  Training (epochs: {epochs} epochs, early-stopping patience={patience})')
    start_time = time.time()
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, scheduler)
        val_loss, val_acc, _, _ = evaluate(model, val_loader)
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_cnt = 0
        else:
            patience_cnt += 1
        if epoch % 10 == 0 or epoch == 1:
            elapsed = time.time() - start_time
            print(f'  Epoch {epoch:3d}/{epochs} | Train Loss={train_loss:.4f} Acc={train_acc:.4f} | Val Loss={val_loss:.4f} Acc={val_acc:.4f} | Best Val={best_val_acc:.4f} | Time={elapsed:.1f}s')
        if patience_cnt >= patience:
            print(f'\n Early stopping (no improvement for {patience}epochs); stopping at epoch {epoch} stopped.')
            break
    elapsed = time.time() - start_time
    print(f'\n Training complete. Elapsed time: {elapsed:.1f}s')
    model.load_state_dict(best_model_state)
    _, test_acc, y_pred, y_true = evaluate(model, test_loader)
    conf_mat = confusion_matrix(y_true, y_pred)
    class_report = classification_report(y_true, y_pred, target_names=[f'digit {i}' for i in range(10)], zero_division=0)
    print(f'\n Test accuracy: {test_acc:.4f}')
    print('\n Classification report: ')
    print(class_report)
    label_accuracies = []
    print('\n' + '=' * 50)
    print(' Class recall: ')
    for i in range(10):
        total = conf_mat[i].sum()
        correct = conf_mat[i, i]
        acc = correct / total if total > 0 else 0.0
        label_accuracies.append(acc)
        print(f'  label {i}: {acc:.4f}({correct}/{total})')
    print('=' * 50)
    os.makedirs(save_dir, exist_ok=True)
    torch.save({'model_state_dict': best_model_state, 'model_arch': model_arch, 'input_dim': input_dim, 'hidden_dims': hidden_dims, 'hidden_dim': hidden_dim, 'num_blocks': num_blocks, 'dropout_rate': dropout_rate, 'test_accuracy': test_acc}, os.path.join(save_dir, f'best_model_{model_arch}.pth'))
    scaler_params = {'mean': scaler.mean_.tolist(), 'scale': scaler.scale_.tolist()}
    with open(os.path.join(save_dir, 'scaler_params.json'), 'w') as f:
        json.dump(scaler_params, f, indent=4)
    _export_onnx(model, input_dim, save_dir, model_arch)
    print(f'\n Model parameters saved to: {save_dir}')
    return {'model': model, 'test_accuracy': test_acc, 'history': history, 'confusion_matrix': conf_mat, 'label_accuracies': label_accuracies, 'scaler': scaler}

def _export_onnx(model, input_dim, save_dir, model_arch):
    try:
        model.eval()
        dummy_input = torch.randn(1, input_dim).to(DEVICE)
        onnx_path = os.path.join(save_dir, f'{model_arch}_model.onnx')
        torch.onnx.export(model, dummy_input, onnx_path, input_names=['features'], output_names=['logits'], dynamic_axes={'features': {0: 'batch_size'}, 'logits': {0: 'batch_size'}}, opset_version=11)
        print(f' ONNX exported: {onnx_path}')
    except Exception as e:
        print(f' ONNX export failed (main workflow unaffected): {e}')

def compare_architectures(base_dir=os.environ.get('COTS_RC_RESULTS_DIR', str(Path(__file__).resolve().parents[1] / 'measured_states')), **kwargs):
    configs = [('MLP-small', 'mlp', [256, 128, 64], 0.3), ('MLP-standard', 'mlp', [512, 256, 128, 64], 0.4), ('MLP-large', 'mlp', [1024, 512, 256, 128], 0.4), ('ResMLP-256', 'resmlp', None, 0.3), ('ResMLP-512', 'resmlp', None, 0.3)]
    results_summary = []
    for name, arch, hdims, dr in configs:
        print(f"\n{'=' * 70}")
        print(f' Evaluating architecture: {name}')
        print(f"{'=' * 70}")
        hd = 512 if '512' in name else 256
        result = train_deep_model(base_dir=base_dir, model_arch=arch, hidden_dims=hdims if arch == 'mlp' else [512, 256, 128, 64], hidden_dim=hd, dropout_rate=dr, epochs=80, **kwargs)
        results_summary.append({'name': name, 'test_acc': result['test_accuracy']})
        print(f" {name} test accuracy: {result['test_accuracy']:.4f}")
    print('\n' + '=' * 60)
    print(' Architecture comparison: ')
    print(f"  {'architecture ':<15} {'test accuracy':>12}")
    print('-' * 40)
    for r in sorted(results_summary, key=lambda x: x['test_acc'], reverse=True):
        print(f"  {r['name']:<15} {r['test_acc'] * 100:>11.2f}%")
    print('=' * 60)
    return results_summary
if __name__ == '__main__':
    result = train_deep_model(base_dir=os.environ.get('COTS_RC_RESULTS_DIR', str(Path(__file__).resolve().parents[1] / 'measured_states')), raw_dim_size=28, pulse_per_group=4, model_arch='mlp', hidden_dims=[512, 256, 128, 64], hidden_dim=256, num_blocks=4, dropout_rate=0.4, batch_size=256, epochs=150, lr=0.001, weight_decay=0.0001, test_size=0.2, remove_invalid=False, max_missing_groups=5, save_dir=str(Path(__file__).resolve().parents[1] / 'model_exports' / 'mlp'))
    print(f"\n Final test accuracy: {result['test_accuracy'] * 100:.2f}%")
    print(f'   Reference baselines require evaluation on the same split.')
