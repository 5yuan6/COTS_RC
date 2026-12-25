from pathlib import Path
import os
import torch
import torchvision
import torchvision.transforms as transforms
import numpy as np
import pickle
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class PulseEncoder:

    def __init__(self, threshold=0.5):
        self.threshold = threshold
        self.PULSE_DURATIONS = [0.001, 0.002, 0.003, 0.004]

    def binarize_image(self, image_tensor):
        if not torch.is_tensor(image_tensor):
            image_tensor = torch.tensor(image_tensor, dtype=torch.float32)
        if len(image_tensor.shape) == 4:
            image_tensor = image_tensor.squeeze(0)
        if len(image_tensor.shape) == 3:
            image_tensor = image_tensor.squeeze(0)
        binary_image = (image_tensor > self.threshold).float()
        return binary_image

    def encode_to_pulse_sequence(self, image_tensor):
        try:
            binary_image = self.binarize_image(image_tensor)
            feature_image = binary_image
            pixel_sequence = feature_image.flatten()
            voltage_sequence = []
            time_sequence = []
            current_time = 0.0
            for idx, pixel_value in enumerate(pixel_sequence):
                pixel_val = pixel_value.item() if torch.is_tensor(pixel_value) else pixel_value
                current_pulse_duration = self.PULSE_DURATIONS[idx % 4]
                if pixel_val > 0.5:
                    voltage_sequence.extend([1.0, 1.0])
                else:
                    voltage_sequence.extend([0.0, 0.0])
                time_sequence.extend([current_time, current_time + current_pulse_duration])
                current_time += current_pulse_duration
            return (time_sequence, voltage_sequence, pixel_sequence.cpu().numpy(), feature_image.cpu().numpy())
        except Exception as e:
            print(f'Pulse encoding failed: {e}')
            return ([], [], [], np.array([]))

def create_save_directory(base_dir=str(Path(__file__).resolve().parents[1] / 'encoded_mnist')):
    if not os.path.exists(base_dir):
        os.makedirs(base_dir)
    return base_dir

def save_pulse_data(save_dir, index, label, time_seq, volt_seq, pixel_seq, feature_img, encoder_params):
    filename = f'mnist_pulse_digit_{label}_index_{index}.pkl'
    filepath = os.path.join(save_dir, filename)
    data = {'sample_index': index, 'digit_label': label, 'time_sequence': time_seq, 'voltage_sequence': volt_seq, 'pixel_sequence': pixel_seq, 'feature_image': feature_img, 'encoder_parameters': encoder_params, 'pulse_count': int(np.sum(pixel_seq > 0.5)), 'total_time': time_seq[-1] if time_seq else 0.0}
    try:
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
        print(f' Data saved to: {filepath}')
    except Exception as e:
        print(f' Save failed (index {index}, label {label}): {e}')

def process_all_dataset(encoder, dataset, save_dir=str(Path(__file__).resolve().parents[1] / 'encoded_mnist')):
    save_dir = create_save_directory(save_dir)
    total_samples = len(dataset)
    print(f'\n Processing all {total_samples} MNIST samples (repeated 1/2/3/4 ms pulse widths)...')
    print('-' * 60)
    all_pulse_counts = []
    all_labels = []
    for i in range(total_samples):
        if i % 100 == 0:
            print(f'Progress: {i}/{total_samples} sample ')
        image, label = dataset[i]
        time_seq, volt_seq, pixel_seq, feature_img = encoder.encode_to_pulse_sequence(image.unsqueeze(0))
        if time_seq and volt_seq and (len(pixel_seq) > 0) and (feature_img.size > 0):
            pulse_count = np.sum(pixel_seq > 0.5)
            all_pulse_counts.append(pulse_count)
            all_labels.append(label)
            encoder_params = {'threshold': encoder.threshold, 'pulse_durations': encoder.PULSE_DURATIONS}
            save_pulse_data(save_dir=save_dir, index=i, label=label, time_seq=time_seq, volt_seq=volt_seq, pixel_seq=pixel_seq, feature_img=feature_img, encoder_params=encoder_params)
        else:
            print(f'  sample  {i}(label {label}): pulse encoding failed; skipping save')
    print('-' * 60)
    print(' All samples processed.')
    return save_dir
if __name__ == '__main__':
    encoder = PulseEncoder(threshold=0.0)
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    test_dataset = torchvision.datasets.MNIST(root=str(Path(__file__).resolve().parents[1] / 'mnist_download'), train=False, download=True, transform=transform)
    pulse_data_dir = process_all_dataset(encoder, test_dataset)
