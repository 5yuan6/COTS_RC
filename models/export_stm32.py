"""Export trained COTS-RC readouts to the float32 arrays used by the STM32 code."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import pickle
from tempfile import NamedTemporaryFile

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
INPUTS = 196
CLASSES = 10
BN_EPS = np.float32(1e-5)  # PyTorch BatchNorm default used by LightCNN.


def read_json(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return data


def checked_array(name: str, value, shape: tuple[int, ...]) -> np.ndarray:
    array = np.asarray(value)
    if array.shape != shape or array.dtype.kind not in "iuf":
        raise ValueError(f"{name}: expected a numeric array of shape {shape}, got {array.shape} ({array.dtype})")
    array = array.astype(np.float32, copy=False)
    if not np.isfinite(array).all():
        raise ValueError(f"{name}: all values must be finite in float32")
    return array


def scaler_arrays(data: dict, prefix: str = "") -> tuple[np.ndarray, np.ndarray]:
    mean = checked_array(prefix + "mean", data[prefix + "mean"], (INPUTS,))
    scale = checked_array(prefix + "scale", data[prefix + "scale"], (INPUTS,))
    if (scale <= 0).any():
        raise ValueError("Every standardization scale must be positive")
    return mean, scale


def c_float(value: np.float32) -> str:
    # Nine significant decimal digits preserve all finite float32 values.
    text = format(float(value), ".9g")
    if "." not in text and "e" not in text:
        text += ".0"
    return text + "f"


def c_array(name: str, values: np.ndarray, *, external: bool = False) -> str:
    if not np.isfinite(values).all():
        raise ValueError(f"{name}: non-finite result after conversion")
    qualifier = "const" if external else "static const"
    dims = "".join(f"[{n}]" for n in values.shape)
    lines = [f"{qualifier} float {name}{dims} = {{"]
    # LR coefficients form a C matrix. CNN kernels use flat, row-major storage.
    matrix = values.ndim == 2
    for row in values.reshape(-1, values.shape[-1]):
        indent = "        " if matrix else "    "
        if matrix:
            lines.append("    {")
        for start in range(0, row.size, 8):
            lines.append(indent + ", ".join(c_float(v) for v in row[start:start + 8]) + ",")
        if matrix:
            lines.append("    },")
    lines.append("};")
    return "\n".join(lines)


def export_lr(directory: Path) -> str:
    params = read_json(directory / "logistic_params.json")
    mean, scale = scaler_arrays(read_json(directory / "scaler_params.json"))
    if params["classes"] != list(range(CLASSES)):
        raise ValueError("The LR firmware expects classes in digit order 0 through 9")
    if (scale < np.float32(1e-8)).any():
        raise ValueError("An LR scale is below FLOAT_PRECISION_EPS in mnist_infer_config.h")
    coef = checked_array("coef", params["coef"], (CLASSES, INPUTS))
    intercept = checked_array("intercept", params["intercept"], (CLASSES,))
    arrays = [
        ("scaler_mean", mean), ("scaler_scale", scale),
        ("logistic_coef", coef), ("logistic_intercept", intercept),
    ]
    declarations = [c_array(name, values, external=True) for name, values in arrays]
    return '#include "mnist_infer_params.h"\n\n' + "\n\n".join(declarations) + "\n"


def cnn_arrays(directory: Path) -> dict[str, np.ndarray]:
    # Keep LR-only exports independent of PyTorch and GPU libraries.
    import torch

    scaler = read_json(directory / "scaler_params_28x7.json")
    if (scaler.get("H"), scaler.get("W")) != (28, 7):
        raise ValueError("Expected a 28x7 CNN scaler")
    mean, scale = scaler_arrays(scaler, "voltage_")
    checkpoint = torch.load(
        directory / "best_cnn_28x7_light.pth", map_location="cpu", weights_only=True
    )
    if not isinstance(checkpoint, dict) or (
        checkpoint.get("arch"), checkpoint.get("H"), checkpoint.get("W")
    ) != ("light", 28, 7):
        raise ValueError("Expected a 28x7 LightCNN checkpoint from train_cnn_readouts.py")
    state = checkpoint["model_state_dict"]
    if not isinstance(state, dict):
        raise ValueError("Expected a model_state_dict mapping")
    unused = set(state)

    def tensor(key: str, shape: tuple[int, ...]) -> np.ndarray:
        value = state[key]
        unused.discard(key)
        if not isinstance(value, torch.Tensor) or not value.is_floating_point():
            raise ValueError(f"{key}: expected a floating-point tensor")
        return checked_array(key, value.detach().float().numpy(), shape)

    def fold(layer: str, bn: str, shape: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
        # Evaluation mode uses the saved running statistics for each output channel.
        channels = (shape[0],)
        weight = tensor(layer + ".weight", shape)
        bias = tensor(layer + ".bias", channels)
        gamma = tensor(bn + ".weight", channels)
        beta = tensor(bn + ".bias", channels)
        mu = tensor(bn + ".running_mean", channels)
        var = tensor(bn + ".running_var", channels)
        unused.discard(bn + ".num_batches_tracked")
        if (var < 0).any():
            raise ValueError(f"{bn}: negative running variance")
        gain = gamma / np.sqrt(var + BN_EPS)
        folded_weight = weight * gain.reshape((-1,) + (1,) * (weight.ndim - 1))
        return folded_weight, (bias - mu) * gain + beta

    arrays = {"cnn_voltage_mean": mean, "cnn_voltage_scale": scale}
    for name, layer, bn, shape in (
        ("conv1", "conv.0", "conv.1", (32, 1, 3, 3)),
        ("conv2", "conv.4", "conv.5", (64, 32, 3, 3)),
        ("fc1", "head.0", "head.1", (128, 576)),
    ):
        weight, bias = fold(layer, bn, shape)
        arrays[f"cnn_{name}_w"] = weight.ravel()
        arrays[f"cnn_{name}_b"] = bias
    arrays["cnn_out_w"] = tensor("head.4.weight", (CLASSES, 128)).ravel()
    arrays["cnn_out_b"] = tensor("head.4.bias", (CLASSES,))
    if unused:
        raise ValueError(f"Unexpected tensors for LightCNN: {sorted(unused)}")
    return arrays


def export_cnn(directory: Path) -> str:
    arrays = cnn_arrays(directory)
    declarations = [c_array(name, values) for name, values in arrays.items()]
    return ("#ifndef CNN_LIGHT_WEIGHTS_H\n#define CNN_LIGHT_WEIGHTS_H\n\n"
            + "\n".join(declarations) + "\n\n#endif\n")


def write_output(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(
        mode="w", encoding="ascii", newline="\n", dir=path.parent, delete=False
    )
    temp = Path(stream.name)
    try:
        with stream:
            stream.write(text)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    results = Path(os.environ.get("COTS_RC_RESULTS_DIR", ROOT / "measured_states"))
    parser.add_argument("--model", choices=("lr", "cnn", "both"), default="both",
                        help="Select LR, 28x7 LW-CNN, or both (default)")
    parser.add_argument("--lr-dir", type=Path, default=results / "model_params_logistic",
                        help="Directory with logistic_params.json and scaler_params.json")
    parser.add_argument("--cnn-dir", type=Path, default=ROOT / "model_exports" / "cnn_28x7",
                        help="Directory with best_cnn_28x7_light.pth and scaler_params_28x7.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "model_exports" / "stm32",
                        help="Destination for lr/ and lwcnn/ (default: model_exports/stm32)")
    args = parser.parse_args()
    try:
        outputs = {}
        if args.model in ("lr", "both"):
            outputs[args.output_dir / "lr" / "mnist_infer_params.c"] = export_lr(args.lr_dir)
        if args.model in ("cnn", "both"):
            outputs[args.output_dir / "lwcnn" / "cnn_light_weights.h"] = export_cnn(args.cnn_dir)
        # Validate both models before writing either file. Preserve the reference firmware.
        for path in outputs:
            if path.resolve().is_relative_to((ROOT / "embedded").resolve()):
                raise ValueError("Choose an output directory outside embedded/ to keep the bundled weights")
        for path, text in outputs.items():
            write_output(path, text)
            print(f"Exported {path}")
    except KeyError as exc:
        parser.error(f"Missing parameter or metadata field: {exc}")
    except (ImportError, OSError, ValueError, TypeError, RuntimeError, EOFError, pickle.UnpicklingError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
