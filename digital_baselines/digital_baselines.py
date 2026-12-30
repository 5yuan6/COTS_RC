"""Prepare two matched 28 x 7 digital baselines for the COTS-RC readouts."""
import argparse
from pathlib import Path
import struct

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle


def load_idx(path, header):
    data = path.read_bytes()
    offset = 4 * len(header)
    if data[:offset] != struct.pack(f">{len(header)}I", *header):
        raise ValueError(f"Unexpected MNIST header in {path}")
    return np.frombuffer(data, dtype=np.uint8, offset=offset).reshape(header[1:])


def downsample(images):
    """Binarize uint8 images, then reduce each horizontal block of four pixels."""
    blocks = (images > 127).reshape(-1, 28, 7, 4)
    return {
        "decimate_first": blocks[..., 0].reshape(-1, 196).astype(np.float64),
        "mean_pool": blocks.mean(axis=-1).reshape(-1, 196),
    }


def split_ids(y):
    # Reproduce the readout loaders' grouping by (label, original sample ID).
    order = shuffle(np.lexsort((np.arange(len(y)), y)), random_state=42)
    dev, test = train_test_split(order, test_size=0.2, stratify=y[order], random_state=42)
    train, val = train_test_split(dev, test_size=0.25, stratify=y[dev], random_state=42)
    return dict(order=order, dev=dev, train=train, val=val, test=test)


def write_csv(folder, x, y):
    """Use the legacy loader's field name for a dimensionless digital feature."""
    folder.mkdir()
    with (folder / "mnist_28x28_continuous_states.csv").open("x", encoding="ascii") as f:
        f.write("sample_index,label,group_idx,final_voltage_mv\n")
        for i, (row, label) in enumerate(zip(x, y)):
            f.writelines(f"{i},{label},{j},{value}\n" for j, value in enumerate(row, 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path, help="MNIST/raw with the two uncompressed t10k files")
    parser.add_argument("out", type=Path, help="New output directory")
    parser.add_argument("--csv", action="store_true", help="Also write input CSVs for the readout scripts")
    args = parser.parse_args()
    images = load_idx(args.raw / "t10k-images-idx3-ubyte", (2051, 10000, 28, 28))
    y = load_idx(args.raw / "t10k-labels-idx1-ubyte", (2049, 10000)).astype(np.int64)
    features = downsample(images)
    args.out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.out / "inputs.npz", **features, y=y, **split_ids(y))
    if args.csv:
        for name, x in features.items():
            write_csv(args.out / name, x, y)


if __name__ == "__main__":
    main()
