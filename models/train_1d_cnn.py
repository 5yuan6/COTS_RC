import os
from pathlib import Path
import argparse
import json
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from train_cnn_readouts import DEVICE, evaluate, load_rc_data, make_loader, train_epoch

class LightCNN1D(nn.Module):

    def __init__(self, num_classes=10, dropout_rate=0.4):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(1, 32, kernel_size=3, padding=1), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2), nn.Conv1d(32, 64, kernel_size=3, padding=1), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2), nn.AdaptiveAvgPool1d(9), nn.Dropout(dropout_rate * 0.75))
        self.head = nn.Sequential(nn.Linear(64 * 9, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(dropout_rate), nn.Linear(128, num_classes))
        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, (nn.Conv1d, nn.Linear)):
                nn.init.kaiming_normal_(module.weight, nonlinearity='relu')
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, sequence):
        features = self.conv(sequence).flatten(1)
        return self.head(features)

def build_1d_dataset(X_raw, y, n_groups, test_size=0.2):
    indices = np.arange(len(y))
    train_val_idx, test_idx = train_test_split(indices, test_size=test_size, random_state=42, stratify=y)
    train_idx, val_idx = train_test_split(train_val_idx, test_size=0.25, random_state=42, stratify=y[train_val_idx])
    scaler_X = StandardScaler()
    X_train = scaler_X.fit_transform(X_raw[train_idx])
    X_val = scaler_X.transform(X_raw[val_idx])
    X_test = scaler_X.transform(X_raw[test_idx])

    def reshape_sequence(array):
        return array.reshape(-1, 1, n_groups).astype(np.float32)
    return {'X_train': reshape_sequence(X_train), 'y_train': y[train_idx], 'X_val': reshape_sequence(X_val), 'y_val': y[val_idx], 'X_test': reshape_sequence(X_test), 'y_test': y[test_idx], 'scaler_X': scaler_X}

def train_1d_cnn(base_dir=os.environ.get('COTS_RC_RESULTS_DIR', str(Path(__file__).resolve().parents[1] / 'measured_states')), raw_dim_size=28, pulse_per_group=4, batch_size=128, epochs=150, lr=0.001, weight_decay=0.0001, dropout_rate=0.4, test_size=0.2, save_dir=str(Path(__file__).resolve().parents[1] / 'model_exports' / 'cnn_1d'), remove_invalid=False, max_missing_groups=5):
    print('\n' + '=' * 70)
    print(f'1D-CNN classification | device: {DEVICE}')
    print('=' * 70)
    X_raw, y, n_groups = load_rc_data(base_dir=base_dir, raw_dim_size=raw_dim_size, pulse_per_group=pulse_per_group, remove_invalid=remove_invalid, max_missing_groups=max_missing_groups)
    data = build_1d_dataset(X_raw, y, n_groups, test_size=test_size)
    print(f"Input layout: 1 x {n_groups} | train={len(data['y_train'])}, val={len(data['y_val'])}, test={len(data['y_test'])}")
    train_loader = make_loader(data['X_train'], data['y_train'], batch_size, True)
    val_loader = make_loader(data['X_val'], data['y_val'], batch_size, False)
    test_loader = make_loader(data['X_test'], data['y_test'], batch_size, False)
    model = LightCNN1D(dropout_rate=dropout_rate).to(DEVICE)
    parameter_count = sum((parameter.numel() for parameter in model.parameters() if parameter.requires_grad))
    print(f'Trainable parameters: {parameter_count:,}')
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    def lr_lambda(epoch):
        warmup = 10
        if epoch < warmup:
            return (epoch + 1) / warmup
        progress = (epoch - warmup) / max(1, epochs - warmup)
        return 0.5 * (1 + np.cos(np.pi * progress))
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    best_val_acc = 0.0
    best_state = None
    patience = 20
    patience_count = 0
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
            best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
            patience_count = 0
        else:
            patience_count += 1
        if epoch == 1 or epoch % 10 == 0:
            print(f'Epoch {epoch:3d}/{epochs} | train={train_acc:.4f} | val={val_acc:.4f} | best={best_val_acc:.4f} | time={time.time() - start_time:.0f}s')
        if patience_count >= patience:
            print(f'Early stopping at epoch {epoch}')
            break
    if best_state is None:
        raise RuntimeError('Training did not produce a valid checkpoint.')
    model.load_state_dict(best_state)
    _, test_acc, y_pred, y_true = evaluate(model, test_loader)
    conf_mat = confusion_matrix(y_true, y_pred)
    label_accuracies = [conf_mat[index, index] / conf_mat[index].sum() if conf_mat[index].sum() > 0 else 0.0 for index in range(10)]
    print(f'\nTest accuracy: {test_acc:.4f}')
    print(classification_report(y_true, y_pred, target_names=[f'digit {index}' for index in range(10)], zero_division=0))
    os.makedirs(save_dir, exist_ok=True)
    checkpoint_path = os.path.join(save_dir, 'best_cnn_1d.pth')
    torch.save({'model_state_dict': best_state, 'arch': '1d', 'input_length': n_groups, 'test_accuracy': test_acc, 'parameter_count': parameter_count}, checkpoint_path)
    scaler_params = {'voltage_mean': data['scaler_X'].mean_.tolist(), 'voltage_scale': data['scaler_X'].scale_.tolist(), 'input_layout': [1, n_groups]}
    with open(os.path.join(save_dir, 'scaler_params_1d.json'), 'w', encoding='utf-8') as file:
        json.dump(scaler_params, file, indent=4)
    try:
        model_for_export = model.to(DEVICE)
        onnx_path = os.path.join(save_dir, 'cnn_1d.onnx')
        torch.onnx.export(model_for_export, torch.randn(1, 1, n_groups, device=DEVICE), onnx_path, input_names=['voltage_sequence'], output_names=['logits'], dynamic_axes={'voltage_sequence': {0: 'batch'}, 'logits': {0: 'batch'}}, opset_version=11)
        print(f'ONNX exported: {onnx_path}')
    except Exception as error:
        print(f'ONNX export skipped: {error}')
    print(f'Checkpoint saved: {checkpoint_path}')
    return {'model': model, 'test_accuracy': test_acc, 'history': history, 'confusion_matrix': conf_mat}

def parse_args():
    parser = argparse.ArgumentParser(description='Train a 1D CNN on 196 RC states.')
    parser.add_argument('--base-dir', default=os.environ.get('COTS_RC_RESULTS_DIR', str(Path(__file__).resolve().parents[1] / 'measured_states')))
    parser.add_argument('--save-dir', default=str(Path(__file__).resolve().parents[1] / 'model_exports' / 'cnn_1d'))
    parser.add_argument('--epochs', type=int, default=150)
    parser.add_argument('--batch-size', type=int, default=128)
    return parser.parse_args()
if __name__ == '__main__':
    args = parse_args()
    train_1d_cnn(base_dir=args.base_dir, save_dir=args.save_dir, epochs=args.epochs, batch_size=args.batch_size)
