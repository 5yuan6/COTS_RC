import os
import atexit
import csv
import pickle
import signal
import time
import zlib
import numpy as np
import serial
from serial import SerialException
SERIAL_PORT = os.environ.get('COTS_RC_SERIAL_PORT', 'COM5')
BAUDRATE = 115200
SERIAL_TIMEOUT_S = 1
RESPONSE_TIMEOUT_S = 60
OPEN_DELAY_S = 2
INTER_IMAGE_DELAY_S = 0.5
RETRY_COUNT = 3
IMAGE_SIDE = 28
IMAGE_PIXELS = IMAGE_SIDE * IMAGE_SIDE
GROUP_SIZE = 4
STATE_COUNT = IMAGE_PIXELS // GROUP_SIZE
ALL_LABELS = list(range(10))
SCRIPT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get('COTS_RC_DATA_DIR', os.path.join(SCRIPT_DIR, 'encoded_mnist'))
RESULT_DIR = os.environ.get('COTS_RC_RESULTS_DIR', os.path.join(SCRIPT_DIR, 'measured_states'))
RESULT_CSV = os.path.join(RESULT_DIR, 'mnist_28x28_continuous_states.csv')
RESULT_PKL = os.path.join(RESULT_DIR, 'mnist_28x28_continuous_states.pkl')
BREAKPOINT_FILE = os.path.join(RESULT_DIR, 'continuous_image_breakpoint.pkl')
running = True
serial_port = None
sample_records = []
completed_ids = set()
next_round = 0
next_label_pos = 0

def request_stop(_signum, _frame):
    global running
    running = False
    print('\nStop requested; stopping after the current image transaction.')
signal.signal(signal.SIGINT, request_stop)

def ensure_result_dir():
    os.makedirs(RESULT_DIR, exist_ok=True)

def atomic_pickle_dump(value, path):
    temp_path = path + '.tmp'
    with open(temp_path, 'wb') as stream:
        pickle.dump(value, stream, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(temp_path, path)

def save_breakpoint():
    ensure_result_dir()
    atomic_pickle_dump({'next_round': next_round, 'next_label_pos': next_label_pos}, BREAKPOINT_FILE)

def load_breakpoint():
    global next_round, next_label_pos
    if not os.path.exists(BREAKPOINT_FILE):
        return
    try:
        with open(BREAKPOINT_FILE, 'rb') as stream:
            saved = pickle.load(stream)
        next_round = max(0, int(saved.get('next_round', 0)))
        next_label_pos = int(saved.get('next_label_pos', 0))
        if not 0 <= next_label_pos < len(ALL_LABELS):
            next_label_pos = 0
    except Exception as exc:
        print(f'Checkpoint unavailable; resuming from existing CSV: {exc}')
        next_round = 0
        next_label_pos = 0

def load_completed_ids():
    if not os.path.exists(RESULT_CSV):
        return
    with open(RESULT_CSV, 'r', newline='', encoding='utf-8') as stream:
        reader = csv.DictReader(stream)
        counts = {}
        for row in reader:
            key = (int(row['label']), int(row['sample_index']))
            counts[key] = counts.get(key, 0) + 1
        completed_ids.update((key for key, count in counts.items() if count == STATE_COUNT))
    print(f'Found in CSV: {len(completed_ids)} complete images.')

def load_sample_records():
    global sample_records
    if not os.path.exists(RESULT_PKL):
        return
    try:
        with open(RESULT_PKL, 'rb') as stream:
            sample_records = pickle.load(stream)
    except Exception as exc:
        print(f'Could not read PKL; using CSV: {exc}')
        sample_records = []

def save_sample_records():
    ensure_result_dir()
    atomic_pickle_dump(sample_records, RESULT_PKL)

def append_sample_to_csv(label, sample_index, states_mv):
    ensure_result_dir()
    new_file = not os.path.exists(RESULT_CSV)
    with open(RESULT_CSV, 'a', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        if new_file:
            writer.writerow(['label', 'sample_index', 'group_idx', 'pulse_count', 'total_pulse_time_s', 'final_voltage_mv'])
        for group_idx, voltage_mv in enumerate(states_mv, start=1):
            writer.writerow([label, sample_index, group_idx, 4, 0.01, f'{voltage_mv:.3f}'])

def load_label_samples(label):
    marker = f'digit_{label}'
    names = [name for name in os.listdir(DATA_DIR) if name.endswith('.pkl') and marker in name]
    samples = []
    for name in names:
        path = os.path.join(DATA_DIR, name)
        try:
            with open(path, 'rb') as stream:
                sample = pickle.load(stream)
            samples.append(sample)
        except Exception as exc:
            print(f'Read failed: {name}: {exc}')
    samples.sort(key=lambda item: int(item['sample_index']))
    return samples

def extract_image_bits(sample):
    if 'pixel_sequence' not in sample:
        raise ValueError('Sample is missing pixel_sequence; cannot reliably recover 784 pixels')
    pixels = np.asarray(sample['pixel_sequence']).reshape(-1)
    if pixels.size != IMAGE_PIXELS:
        raise ValueError(f'Pixel count: {pixels.size}, expected {IMAGE_PIXELS}')
    bits = ''.join(('1' if float(value) > 0.0 else '0' for value in pixels))
    return bits

def read_image_response(port):
    lines = []
    observed = []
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
            lines = []
            started = True
        elif line == 'DATA_END' and started:
            break
        elif started:
            lines.append(line)
    else:
        detail = ' | '.join(observed[-8:]) if observed else 'No serial data received'
        raise TimeoutError(f'Timed out waiting for STM32 image results; received: {detail}')
    image_line = next((line for line in lines if line.startswith('IMAGE,')), None)
    states_line = next((line for line in lines if line.startswith('STATES,')), None)
    if image_line is None or states_line is None:
        error_line = next((line for line in lines if line.startswith('ERROR,')), '')
        raise ValueError(f'Invalid STM32 response format: {error_line}')
    image_fields = image_line.split(',')
    if len(image_fields) != 4:
        raise ValueError('Invalid field count in IMAGE response')
    returned_label = int(image_fields[1])
    returned_index = int(image_fields[2])
    returned_count = int(image_fields[3])
    states = [float(value) for value in states_line.split(',')[1:]]
    if returned_count != STATE_COUNT or len(states) != STATE_COUNT:
        raise ValueError(f'Invalid state count: declared {returned_count}, actual {len(states)}, expected {STATE_COUNT}')
    return (returned_label, returned_index, states)

def verify_continuous_firmware(port):
    port.reset_input_buffer()
    port.write(b'PING\r\n')
    port.flush()
    deadline = time.monotonic() + 3.0
    observed = []
    while time.monotonic() < deadline:
        raw = port.readline()
        if not raw:
            continue
        line = raw.decode('ascii', errors='ignore').strip()
        if not line:
            continue
        observed.append(line)
        if line.startswith('READY,SEND_IMAGE,784_BITS,196_STATES'):
            print(f'STM32 firmware handshake succeeded: {line}')
            return
    detail = ' | '.join(observed[-8:]) if observed else 'No serial data received'
    raise RuntimeError(f'{SERIAL_PORT}Continuous-acquisition firmware handshake failed; received: {detail}. Check the flashed firmware and the USART1 PA9/PA10 serial connection.')

def send_whole_image(port, label, sample_index, bits):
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
            returned_label, returned_index, states = read_image_response(port)
            if returned_label != label or returned_index != sample_index:
                raise ValueError(f'Response sample mismatch: received ({returned_label},{returned_index}), expected ({label},{sample_index})')
            return states
        except (TimeoutError, ValueError, SerialException) as exc:
            last_error = exc
            print(f'Image transaction failed, attempt {attempt}/{RETRY_COUNT}: {exc}')
            time.sleep(0.5)
    raise RuntimeError(f'Repeated image transaction failures: {last_error}')

def advance_position(round_index, label_pos):
    global next_round, next_label_pos
    if label_pos + 1 < len(ALL_LABELS):
        next_round = round_index
        next_label_pos = label_pos + 1
    else:
        next_round = round_index + 1
        next_label_pos = 0

def close_and_save():
    try:
        save_breakpoint()
        if sample_records:
            save_sample_records()
    except Exception as exc:
        print(f'Failed to save on exit: {exc}')
    if serial_port is not None and serial_port.is_open:
        serial_port.close()
atexit.register(close_and_save)

def main():
    global serial_port
    ensure_result_dir()
    load_breakpoint()
    load_completed_ids()
    load_sample_records()
    label_data = {label: load_label_samples(label) for label in ALL_LABELS}
    max_rounds = max((len(items) for items in label_data.values()), default=0)
    if max_rounds == 0:
        raise RuntimeError(f'No samples found in {DATA_DIR}')
    print(f'Loaded: up to {max_rounds}rounds; one transmission per image{IMAGE_PIXELS}bits; STM32 continuously generates {STATE_COUNT}groups and returns {STATE_COUNT}states.')
    serial_port = serial.Serial(SERIAL_PORT, BAUDRATE, timeout=SERIAL_TIMEOUT_S, write_timeout=5)
    time.sleep(OPEN_DELAY_S)
    verify_continuous_firmware(serial_port)
    processed_since_pkl = 0
    for round_index in range(next_round, max_rounds):
        start_pos = next_label_pos if round_index == next_round else 0
        for label_pos in range(start_pos, len(ALL_LABELS)):
            if not running:
                return
            label = ALL_LABELS[label_pos]
            samples = label_data[label]
            if round_index >= len(samples):
                advance_position(round_index, label_pos)
                save_breakpoint()
                continue
            sample = samples[round_index]
            sample_index = int(sample['sample_index'])
            key = (label, sample_index)
            if key in completed_ids:
                advance_position(round_index, label_pos)
                save_breakpoint()
                continue
            bits = extract_image_bits(sample)
            states_mv = send_whole_image(serial_port, label, sample_index, bits)
            append_sample_to_csv(label, sample_index, states_mv)
            sample_records.append({'label': label, 'sample_index': sample_index, 'states_mv': states_mv})
            completed_ids.add(key)
            processed_since_pkl += 1
            advance_position(round_index, label_pos)
            save_breakpoint()
            if processed_since_pkl >= 10:
                save_sample_records()
                processed_since_pkl = 0
            print(f'Completed label={label}, sample={sample_index}: 196 states; total complete images: {len(completed_ids)}')
            time.sleep(INTER_IMAGE_DELAY_S)
    save_sample_records()
    if os.path.exists(BREAKPOINT_FILE):
        os.remove(BREAKPOINT_FILE)
    print(f'Complete. Results: {RESULT_DIR}')
if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        request_stop(None, None)
    except Exception as exc:
        print(f'Program stopped: {exc}')
        raise
