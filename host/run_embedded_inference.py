from __future__ import annotations
from pathlib import Path
import argparse
import os
import csv
import json
import pickle
import signal
import time
import zlib
import numpy as np
import serial
from serial import SerialException
BAUDRATE = 115200
IMAGE_PIXELS = 784
RESPONSE_TIMEOUT_S = 12.0
RETRY_COUNT = 3
SCRIPT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = SCRIPT_DIR / 'encoded_mnist'
DEFAULT_TEST_INDEX = Path(os.environ.get('COTS_RC_RESULTS_DIR', str(SCRIPT_DIR / 'measured_states'))) / 'mnist_test_set_indices_28x28_pool4.json'
running = True

def request_stop(_signum, _frame):
    global running
    running = False
    print('\nStop requested; exiting after the current serial operation.')
signal.signal(signal.SIGINT, request_stop)

def parse_args():
    parser = argparse.ArgumentParser(description='STM32 LR/CNN full-image deployment test')
    parser.add_argument('--model', choices=('lr', 'cnn'), required=True, help='Must match the firmware currently flashed to the MCU')
    parser.add_argument('--port', default='COM5')
    parser.add_argument('--data-dir', type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument('--test-index', type=Path, default=DEFAULT_TEST_INDEX, help='Fixed 2000-image test split saved during training')
    parser.add_argument('--all', action='store_true', help='Test all 10000 images; by default use the fixed 2000-image test split')
    parser.add_argument('--limit', type=int, default=None, help='Test only the first N selected samples; by default test the full selected split')
    parser.add_argument('--output', type=Path, default=None)
    parser.add_argument('--fresh', action='store_true', help='Clear existing results for this model and restart')
    return parser.parse_args()

def load_label_samples(data_dir: Path, label: int):
    marker = f'digit_{label}'
    samples = []
    for path in data_dir.iterdir():
        if path.suffix.lower() != '.pkl' or marker not in path.name:
            continue
        try:
            with path.open('rb') as stream:
                samples.append(pickle.load(stream))
        except Exception as exc:
            print(f'Skipping unreadable sample: {path.name}: {exc}')
    samples.sort(key=lambda item: int(item['sample_index']))
    return samples

def iter_balanced_samples(data_dir: Path):
    by_label = {label: load_label_samples(data_dir, label) for label in range(10)}
    print('Samples per class: ' + ', '.join((f'{label}:{len(items)}' for label, items in by_label.items())))
    max_count = max((len(items) for items in by_label.values()), default=0)
    for sample_pos in range(max_count):
        for label in range(10):
            if sample_pos < len(by_label[label]):
                yield (label, by_label[label][sample_pos])

def iter_test_samples(data_dir: Path, index_path: Path):
    if not index_path.is_file():
        raise FileNotFoundError(f'Test split file does not exist: {index_path}')
    metadata = json.loads(index_path.read_text(encoding='utf-8'))
    entries = metadata.get('test_samples', [])
    if len(entries) != 2000:
        raise ValueError(f'Test split contains {len(entries)}images; expected 2000')
    print(f'Using the fixed training-time test split: {index_path}(total: {len(entries)}images)')
    for label, sample_index, filename in entries:
        path = data_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f'Test sample does not exist: {path}')
        with path.open('rb') as stream:
            sample = pickle.load(stream)
        if int(sample['sample_index']) != int(sample_index):
            raise ValueError(f'Sample index mismatch: {path.name}')
        yield (int(label), sample)

def extract_image_bits(sample):
    if 'pixel_sequence' not in sample:
        raise ValueError('Sample is missing pixel_sequence; cannot recover 784 pixels')
    pixels = np.asarray(sample['pixel_sequence']).reshape(-1)
    if pixels.size != IMAGE_PIXELS:
        raise ValueError(f'Pixel count: {pixels.size}, expected {IMAGE_PIXELS}')
    return ''.join(('1' if float(value) > 0.0 else '0' for value in pixels))

def expected_handshake(model: str):
    suffix = 'LR_196_DEPLOY' if model == 'lr' else 'CNN_28X7_LIGHT_DEPLOY'
    return f'READY,SEND_IMAGE,784_BITS,196_STATES,{suffix}'

def verify_firmware(port, model: str):
    expected = expected_handshake(model)
    port.reset_input_buffer()
    port.write(b'PING\r\n')
    port.flush()
    observed = []
    deadline = time.monotonic() + 4.0
    while time.monotonic() < deadline:
        raw = port.readline()
        if not raw:
            continue
        line = raw.decode('ascii', errors='ignore').strip()
        if line:
            observed.append(line)
        if line == expected:
            print(f'Firmware handshake succeeded: {line}')
            return
    detail = ' | '.join(observed[-8:]) if observed else 'No serial data received'
    raise RuntimeError(f'Firmware and --model {model} mismatch. Expected: {expected}; actual: {detail}')

def read_result(port, model: str):
    prefix = 'LR_RESULT,' if model == 'lr' else 'CNN_RESULT,'
    lines, observed = ([], [])
    started = False
    deadline = time.monotonic() + RESPONSE_TIMEOUT_S
    while running and time.monotonic() < deadline:
        raw = port.readline()
        if not raw:
            continue
        line = raw.decode('ascii', errors='ignore').strip()
        if line:
            observed.append(line)
        if line == 'DATA_START':
            lines, started = ([], True)
        elif line == 'DATA_END' and started:
            break
        elif started:
            lines.append(line)
    else:
        detail = ' | '.join(observed[-8:]) if observed else 'No serial data received'
        raise TimeoutError(f'Timed out waiting for inference results; received: {detail}')
    error = next((line for line in lines if line.startswith('ERROR,')), None)
    if error:
        raise ValueError(f'STM32 returned an error: {error}')
    result = next((line for line in lines if line.startswith(prefix)), None)
    if result is None:
        raise ValueError(f"Invalid response format: {' | '.join(lines)}")
    fields = result.split(',')
    required = 6 if model == 'cnn' else 5
    if len(fields) != required:
        raise ValueError(f'Result field count: {len(fields)}, expected {required}')
    return {'true_label': int(fields[1]), 'sample_index': int(fields[2]), 'pred_label': int(fields[3]), 'correct': int(fields[4]), 'score': float(fields[5]) if model == 'cnn' else ''}

def send_image(port, model: str, label: int, sample_index: int, bits: str):
    crc = zlib.crc32(bits.encode('ascii')) & 4294967295
    command = f'SEND_IMAGE,{label},{sample_index},{IMAGE_PIXELS},{crc:08X},{bits}\r\n'
    if len(command) >= 4096:
        raise ValueError('Full-image command exceeds the STM32 serial buffer')
    last_error = None
    for attempt in range(1, RETRY_COUNT + 1):
        try:
            port.reset_input_buffer()
            port.write(command.encode('ascii'))
            port.flush()
            result = read_result(port, model)
            if (result['true_label'], result['sample_index']) != (label, sample_index):
                raise ValueError(f"Response sample mismatch: received ({result['true_label']},{result['sample_index']}), expected ({label},{sample_index})")
            return result
        except (TimeoutError, ValueError, SerialException) as exc:
            last_error = exc
            print(f'Communication failed, attempt {attempt}/{RETRY_COUNT}: {exc}')
            time.sleep(0.5)
    raise RuntimeError(f'consecutive {RETRY_COUNT}failures: {last_error}')

def load_completed(output: Path):
    completed, correct, total = (set(), 0, 0)
    if not output.exists():
        return (completed, correct, total)
    with output.open('r', newline='', encoding='utf-8-sig') as stream:
        for row in csv.DictReader(stream):
            completed.add((int(row['true_label']), int(row['sample_index'])))
            correct += int(row['correct'])
            total += 1
    return (completed, correct, total)

def append_result(output: Path, model: str, result: dict, elapsed_s: float):
    output.parent.mkdir(parents=True, exist_ok=True)
    new_file = not output.exists()
    with output.open('a', newline='', encoding='utf-8-sig') as stream:
        writer = csv.writer(stream)
        if new_file:
            writer.writerow(['model', 'true_label', 'sample_index', 'pred_label', 'correct', 'score', 'elapsed_s', 'timestamp'])
        writer.writerow([model, result['true_label'], result['sample_index'], result['pred_label'], result['correct'], result['score'], f'{elapsed_s:.4f}', time.strftime('%Y-%m-%d %H:%M:%S')])
        stream.flush()

def main():
    args = parse_args()
    data_dir = args.data_dir.resolve()
    if not data_dir.is_dir():
        raise FileNotFoundError(f'Data directory does not exist: {data_dir}')
    subset_name = 'all' if args.all else 'test'
    output = (args.output or SCRIPT_DIR / 'deploy_results' / f'{args.model}_{subset_name}_results.csv').resolve()
    if args.fresh and output.exists():
        output.unlink()
    completed, correct, total = load_completed(output)
    print(f'Model: {args.model.upper()}; existing results: {total}; output: {output}')
    sent_this_run = 0
    with serial.Serial(args.port, BAUDRATE, timeout=0.2, write_timeout=5) as port:
        time.sleep(1.0)
        verify_firmware(port, args.model)
        candidates = iter_balanced_samples(data_dir) if args.all else iter_test_samples(data_dir, args.test_index.resolve())
        for label, sample in candidates:
            if not running or (args.limit is not None and sent_this_run >= args.limit):
                break
            sample_index = int(sample['sample_index'])
            key = (label, sample_index)
            if key in completed:
                continue
            start = time.monotonic()
            result = send_image(port, args.model, label, sample_index, extract_image_bits(sample))
            elapsed = time.monotonic() - start
            append_result(output, args.model, result, elapsed)
            completed.add(key)
            sent_this_run += 1
            total += 1
            correct += result['correct']
            print(f"[{total}] truth={label} prediction={result['pred_label']} {('correct' if result['correct'] else 'incorrect')} cumulative accuracy={correct / total:.4%} elapsed={elapsed:.2f}s")
            time.sleep(0.5)
    if total:
        print(f'Complete: {total}images, correct: {correct}images, accuracy={correct / total:.4%}')
    else:
        print('No new or existing results.')
if __name__ == '__main__':
    main()
