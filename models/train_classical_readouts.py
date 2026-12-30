import os
from pathlib import Path
import pandas as pd
import numpy as np
import json
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.utils import shuffle
import onnx
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
import onnxruntime as ort

def export_onnx_model(model, scaler, feature_dim, save_dir, model_type, input_name='features'):
    os.makedirs(save_dir, exist_ok=True)
    onnx_filename = f'{model_type}_mnist_model.onnx'
    onnx_path = os.path.join(save_dir, onnx_filename)
    initial_type = [(input_name, FloatTensorType([None, feature_dim]))]
    try:
        onnx_model = convert_sklearn(model, initial_types=initial_type, target_opset=11, options={type(model): {'zipmap': False}})
        onnx.save_model(onnx_model, onnx_path)
        print(f' ONNX model saved: {onnx_path}')
        ort_session = ort.InferenceSession(onnx_path)
        test_input = np.random.randn(1, feature_dim).astype(np.float32)
        ort_output = ort_session.run(None, {input_name: test_input})
        print(f' ONNX model verified: input dimension {test_input.shape} → output dimension {ort_output[0].shape}')
        full_pipeline = Pipeline([('scaler', scaler), ('model', model)])
        onnx_full_path = os.path.join(save_dir, f'{model_type}_mnist_full_pipeline.onnx')
        onnx_full_model = convert_sklearn(full_pipeline, initial_types=[(input_name, FloatTensorType([None, feature_dim]))], target_opset=11, options={type(model): {'zipmap': False}})
        onnx.save_model(onnx_full_model, onnx_full_path)
        print(f' Full ONNX pipeline with scaling saved: {onnx_full_path}')
        return (onnx_path, onnx_full_path)
    except Exception as e:
        print(f' ONNX model export failed: {str(e)}')
        return (None, None)

def export_model_params(results, save_dir, model_type):
    os.makedirs(save_dir, exist_ok=True)
    scaler_params = {'mean': results['scaler'].mean_.tolist(), 'scale': results['scaler'].scale_.tolist()}
    with open(os.path.join(save_dir, 'scaler_params.json'), 'w', encoding='utf-8') as f:
        json.dump(scaler_params, f, indent=4)
    print(f" Scaler parameters saved: {os.path.join(save_dir, 'scaler_params.json')}")
    model_params = {}
    if model_type == 'logistic':
        model_params = {'coef': results['model'].coef_.tolist(), 'intercept': results['model'].intercept_.tolist(), 'classes': results['model'].classes_.tolist()}
        with open(os.path.join(save_dir, 'logistic_params.json'), 'w', encoding='utf-8') as f:
            json.dump(model_params, f, indent=4)
        pd.DataFrame(model_params['coef']).to_csv(os.path.join(save_dir, 'logistic_coef.csv'), index=False, header=False)
        pd.DataFrame(model_params['intercept']).to_csv(os.path.join(save_dir, 'logistic_intercept.csv'), index=False, header=False)
    elif model_type == 'rf' or model_type == 'dt':
        is_rf = model_type == 'rf'
        trees_to_export = results['model'].estimators_ if is_rf else [results['model']]
        n_estimators = min(10, len(trees_to_export)) if is_rf else 1
        rf_params = {'model_type': model_type, 'n_estimators': n_estimators, 'max_depth': results['model'].max_depth if hasattr(results['model'], 'max_depth') else None, 'trees': []}
        for i in range(n_estimators):
            tree = trees_to_export[i]
            tree_param = {'feature': tree.tree_.feature.tolist(), 'threshold': tree.tree_.threshold.tolist(), 'children_left': tree.tree_.children_left.tolist(), 'children_right': tree.tree_.children_right.tolist(), 'value': tree.tree_.value.tolist()}
            rf_params['trees'].append(tree_param)
            pd.DataFrame({'feature': tree_param['feature'], 'threshold': tree_param['threshold'], 'left': tree_param['children_left'], 'right': tree_param['children_right']}).to_csv(os.path.join(save_dir, f'{model_type}_tree_{i}.csv'), index=False)
        with open(os.path.join(save_dir, f'{model_type}_params.json'), 'w', encoding='utf-8') as f:
            json.dump(rf_params, f, indent=4)
    feature_rules = {'n_groups': results['n_groups'], 'feature_dim': results['feature_matrix'].shape[1]}
    with open(os.path.join(save_dir, 'feature_rules.json'), 'w', encoding='utf-8') as f:
        json.dump(feature_rules, f, indent=4)
    export_test_dataset(results, save_dir)
    print(f'\n Exporting ONNX model for Cube.AI...')
    export_onnx_model(model=results['model'], scaler=results['scaler'], feature_dim=results['feature_matrix'].shape[1], save_dir=save_dir, model_type=model_type)
    print(f' All model parameters saved to: {save_dir}')
    return (scaler_params, model_params, feature_rules)

def export_test_dataset(results, save_dir):
    test_dir = os.path.join(save_dir, 'test_data')
    os.makedirs(test_dir, exist_ok=True)
    X_test_raw = results['X_test_raw']
    y_test = results['y_test']
    y_pred = results['y_pred']
    pd.DataFrame(X_test_raw).to_csv(os.path.join(test_dir, 'test_features_raw.csv'), index=False, header=False)
    pd.DataFrame(y_test, columns=['true_label']).to_csv(os.path.join(test_dir, 'test_labels_true.csv'), index=False)
    pd.DataFrame(y_pred, columns=['pred_label']).to_csv(os.path.join(test_dir, 'test_labels_pred.csv'), index=False)
    print(f' Test set saved to: {test_dir}')
    print(f'   Test samples: {len(X_test_raw)} | feature dimension: {X_test_raw.shape[1]}')

def mnist_rc_adaptive_classification(feature_col='final_voltage_mv', label_col='label', group_col='group_idx', sample_col='sample_index', model_type='logistic', test_size=0.2, cv_folds=3, remove_invalid=True, raw_dim_size=28, pulse_per_group=4, base_dir=os.environ.get('COTS_RC_RESULTS_DIR', str(Path(__file__).resolve().parents[1] / 'measured_states')), auto_adjust_model_params=True, outlier_iqr_factor=1.5, max_missing_groups=5):
    total_raw_pulses = raw_dim_size * raw_dim_size
    n_groups = total_raw_pulses // pulse_per_group
    dim_str = f'{raw_dim_size}x{raw_dim_size}_pool{pulse_per_group}'
    print(f' Initializing {dim_str}modeling | raw pulse count={total_raw_pulses} | every {pulse_per_group}pulses per group | final group count={n_groups} | model type={model_type}')
    RESULT_SAVE_DIR = base_dir
    CSV_FILENAME = 'mnist_28x28_continuous_states.csv'
    CSV_PATH = os.path.join(RESULT_SAVE_DIR, CSV_FILENAME)
    if not os.path.exists(RESULT_SAVE_DIR):
        raise FileNotFoundError(f' Cannot find {dim_str}grouped-results directory at: {RESULT_SAVE_DIR}')
    if not os.path.exists(CSV_PATH):
        error_csvs = [f for f in os.listdir(RESULT_SAVE_DIR) if f.startswith(f'mnist_{raw_dim_size}x{raw_dim_size}_error_results_') or (f.startswith('mnist_error_results_') and f.endswith('.csv'))]
        if error_csvs:
            CSV_PATH = os.path.join(RESULT_SAVE_DIR, error_csvs[0])
            print(f' Default CSV not found; using error-backup CSV: {CSV_PATH}')
        else:
            raise FileNotFoundError(f' Cannot find {dim_str}grouped CSV file at: {CSV_PATH}')
    print(f' Reading {dim_str}grouped data: {CSV_PATH}')
    df = pd.read_csv(CSV_PATH, encoding='utf-8')
    print(f'\n Raw data: total records={len(df)} | label range={df[label_col].min()}-{df[label_col].max()}')
    required_cols = [feature_col, label_col, group_col, sample_col]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f' CSV is missing required columns: {required_cols}')
    group_range = (df[group_col].min(), df[group_col].max())
    print(f' Group index range: {group_range[0]}-{group_range[1]}(expected 1-{n_groups})')
    if group_range[1] != n_groups:
        print(f' Warning: maximum group index ({group_range[1]}) differs from expected group count ({n_groups}) mismatch!')
        print(f'  → Check original dimension: {raw_dim_size}×{raw_dim_size}, every {pulse_per_group}pulses per group; expected {n_groups}groups')
    if remove_invalid:
        invalid_mask = df[feature_col] < 0
        invalid_count = invalid_mask.sum()
        df = df[~invalid_mask].reset_index(drop=True)
        if invalid_count > 0:
            print(f' Removing {invalid_count}invalid group records (voltage <= 0); remaining valid records: {len(df)}')
    print(f'\n Reshaping voltage groups into {n_groups}-dimensional feature vectors (missing > {max_missing_groups}groups causes sample removal)')
    sample_groups = df.groupby([label_col, sample_col])
    valid_samples = []
    feature_matrix = []
    label_vector = []
    discarded_samples = 0
    for (label, sample_idx), group_df in sample_groups:
        group_df_sorted = group_df.sort_values(by=group_col).reset_index(drop=True)
        sample_voltages = group_df_sorted[feature_col].values
        missing_count = n_groups - len(sample_voltages)
        if len(sample_voltages) > n_groups:
            sample_voltages = sample_voltages[:n_groups]
            print(f' sample ({label},{sample_idx}) has {len(group_df)}groups; truncating to {n_groups}groups')
        elif missing_count > max_missing_groups:
            print(f' sample ({label},{sample_idx}) is missing {missing_count}groups (>{max_missing_groups}); discarding sample')
            discarded_samples += 1
            continue
        elif missing_count > 0:
            sample_voltages = np.pad(sample_voltages, (0, missing_count), mode='constant', constant_values=0)
            print(f' sample ({label},{sample_idx}) has only {len(group_df)}groups; padding {missing_count}zeros to reach {n_groups}groups (missing <= {max_missing_groups})')
        if remove_invalid and np.all(sample_voltages <= 0):
            print(f' sample ({label},{sample_idx}) has no valid voltage values; discarding sample')
            discarded_samples += 1
            continue
        valid_samples.append((label, sample_idx))
        feature_matrix.append(sample_voltages)
        label_vector.append(label)
    print(f'\n Sample processing complete | discarded: {discarded_samples}samples with excessive missing/invalid data | remaining valid samples: {len(valid_samples)}')
    X = np.array(feature_matrix)
    y = np.array(label_vector)
    v_samples = np.array(valid_samples, dtype=object)
    X, y, v_samples = shuffle(X, y, v_samples, random_state=42)
    valid_samples = v_samples.tolist()
    print(f' Reshaping complete | valid samples: {len(X)} | feature dimension: {X.shape[1]}')
    print(f' Voltage statistics: mean={X.mean():.2f}mV | standard deviation={X.std():.2f}mV | range=[{X.min():.2f}, {X.max():.2f}]mV')
    print(f'   Samples per class: {pd.Series(y).value_counts().sort_index().to_dict()}')
    if len(X) < 5:
        raise ValueError(f' Too few valid samples (only {len(X)}); cannot train a model!')
    train_indices, test_indices = train_test_split(
        np.arange(len(y)), test_size=test_size, random_state=42, stratify=y
    )
    X_train_raw, y_train = X[train_indices], y[train_indices]
    X_test_raw, y_test = X[test_indices], y[test_indices]
    if model_type == 'logistic':
        param_grid = {'C': [0.01, 0.05, 0.1, 0.5], 'max_iter': [5000, 10000], 'solver': ['saga']}
        base_model = LogisticRegression(class_weight='balanced', random_state=42)
    elif model_type == 'dt':
        param_grid = {'max_depth': [10, 15, 20, 25], 'min_samples_split': [2, 5, 10], 'min_samples_leaf': [1, 2, 4], 'criterion': ['gini', 'entropy']}
        base_model = DecisionTreeClassifier(class_weight='balanced', random_state=42)
    elif model_type == 'rf':
        param_grid = {'n_estimators': [20, 50], 'max_depth': [12, 15], 'min_samples_leaf': [5]}
        base_model = RandomForestClassifier(class_weight='balanced', random_state=42, n_jobs=-1)
    else:
        raise ValueError('model_type must be logistic, dt, or rf')

    pipeline = Pipeline([('scaler', StandardScaler()), ('model', base_model)])
    grid = GridSearchCV(
        pipeline, {f'model__{key}': values for key, values in param_grid.items()},
        cv=cv_folds or 3, scoring='accuracy', n_jobs=-1, refit=True
    )
    grid.fit(X_train_raw, y_train)
    scaler = grid.best_estimator_.named_steps['scaler']
    model = grid.best_estimator_.named_steps['model']
    cv_accuracy = float(grid.best_score_)
    print(f' Best {model_type} parameters: {grid.best_params_}')
    print(f' {grid.n_splits_}-fold training CV accuracy: {cv_accuracy:.4f}')
    y_pred = grid.predict(X_test_raw)
    test_accuracy = accuracy_score(y_test, y_pred)
    class_report = classification_report(y_test, y_pred, zero_division=0, target_names=[f'digit {i}' for i in range(10)])
    conf_mat = confusion_matrix(y_test, y_pred)
    print(f'\n Training complete | test accuracy: {test_accuracy:.4f}')
    print('\n Classification report: ')
    print(class_report)
    print('\n' + '=' * 50)
    print(' Class recall (correct predictions / true class count): ')
    print('=' * 50)
    label_accuracies = []
    for i in range(10):
        total = np.sum(conf_mat[i, :])
        correct = conf_mat[i, i]
        acc = correct / total if total > 0 else 0.0
        label_accuracies.append(acc)
        print(f'label {i}: {acc:.4f}({correct}/{total})')
    max_acc = max(label_accuracies)
    max_label = np.argmax(label_accuracies)
    print(f'\n Highest class accuracy: class {max_label}, accuracy {max_acc:.4f}')
    print('=' * 50)
    filename_template = 'mnist_pulse_digit_{label}_index_{sample_idx}.pkl'
    test_set_files = []
    for idx in test_indices:
        label, sample_idx = valid_samples[idx]
        filename = filename_template.format(label=label, sample_idx=sample_idx)
        test_set_files.append((label, sample_idx, filename))

    def convert_numpy_types(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        else:
            return obj
    test_indices_filename = f'mnist_test_set_indices_{raw_dim_size}x{raw_dim_size}_pool{pulse_per_group}.json'
    test_indices_save_path = os.path.join(base_dir, test_indices_filename)
    test_indices_meta = {'dim_str': f'{raw_dim_size}x{raw_dim_size}_pool{pulse_per_group}', 'total_test_samples': len(test_set_files), 'test_samples': test_set_files}
    with open(test_indices_save_path, 'w', encoding='utf-8') as f:
        json.dump(test_indices_meta, f, indent=4, default=convert_numpy_types)
    print(f'\n Test split with filenames saved to: {test_indices_save_path}')
    print(f' Test samples: {len(test_set_files)}(loaded by filename to preserve sample alignment)')
    return {'model': model, 'scaler': scaler, 'pca': None, 'cv_accuracy': cv_accuracy, 'test_accuracy': test_accuracy, 'classification_report': class_report, 'confusion_matrix': conf_mat, 'label_accuracies': label_accuracies, 'max_label_acc': (max_label, max_acc), 'feature_matrix': X, 'label_vector': y, 'n_groups': n_groups, 'discarded_samples': discarded_samples, 'X_test_raw': X_test_raw, 'y_test': y_test, 'y_pred': y_pred}
if __name__ == '__main__':
    summaries = []
    active_base_dir = os.environ.get('COTS_RC_RESULTS_DIR', str(Path(__file__).resolve().parents[1] / 'measured_states'))
    for model_type in ('logistic', 'dt', 'rf'):
        try:
            print(f"\n{'#' * 80}\nEvaluating model: {model_type.upper()}\n{'#' * 80}")
            results = mnist_rc_adaptive_classification(model_type=model_type, remove_invalid=False, raw_dim_size=28, pulse_per_group=4, base_dir=active_base_dir, auto_adjust_model_params=True, outlier_iqr_factor=1.5, max_missing_groups=5)
            summaries.append((model_type, results['test_accuracy'], results['cv_accuracy']))
            export_model_params(results=results, save_dir=os.path.join(active_base_dir, f'model_params_{model_type}'), model_type=model_type)
        except Exception as e:
            print(f'\n {model_type.upper()}run failed: {str(e)}')
            import traceback
            traceback.print_exc()
    print(f"\n{'=' * 80}\nLOGISTIC / DT / RF test summary\n{'=' * 80}")
    for model_type, test_accuracy, cv_accuracy in summaries:
        print(f'{model_type.upper():<10} | test={test_accuracy:.4f} | training CV={cv_accuracy:.4f}')
