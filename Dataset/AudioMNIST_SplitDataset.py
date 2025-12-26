import torch
from torch.utils.data import Dataset
import librosa
import numpy as np
import scipy
import os
import json
from glob import glob


class AudioMNIST_SplitDataset(Dataset):
    def __init__(
        self,
        root=None,
        meta_file="audioMNIST_meta.txt",
        target_sample_rate=12000,
        duration=None,
        transform=None,
        reshapeDimensions=(2, 128, 125),
        mode="full60",                   # full60 | mixed23 | german40 | all
        german_subset=("01", "02", "03") # used only for mixed23
    ):
        super().__init__()

        BASE_DIR = os.path.dirname(os.path.abspath(__file__))

        # Default: point to main AudioMnist raw dataset
        DEFAULT_DATA_ROOT = os.path.abspath(
            os.path.join(BASE_DIR, "..", "..", "AudioMnist", "Dataset", "Data")
        )

        self.root = DEFAULT_DATA_ROOT if root is None else root
        self.meta_file = os.path.join(self.root, meta_file)

        self.target_sample_rate = target_sample_rate
        self.duration = duration
        self.transform = transform
        self.reshapeDimensions = reshapeDimensions
        self.n_fft = 512

        self.mode = mode
        self.german_subset = set(german_subset)

        with open(self.meta_file, "r") as f:
            self.meta_json = json.load(f)

        self.samples = self._build_samples()

        print(
            f"[AudioMNIST_SplitDataset] mode={self.mode} | "
            f"samples={len(self.samples)}"
        )

    def _build_samples(self):
        samples = []

        speaker_dirs = sorted(os.listdir(self.root))

        german_speakers = []
        non_german_speakers = []

        for spk in speaker_dirs:
            meta = self.meta_json.get(spk, {})
            accent = meta.get("accent", "").lower()

            # Handles: German, german, German/Spanish, etc.
            if "german" in accent:
                german_speakers.append(spk)
            else:
                non_german_speakers.append(spk)

        if self.mode in ["all", "full60"]:
            # Complete dataset (60 speakers)
            selected_speakers = speaker_dirs

        elif self.mode == "mixed23":
            # 3 Germans + all non-Germans (20)
            selected_speakers = list(self.german_subset) + non_german_speakers

        elif self.mode == "german40":
            # All German speakers
            selected_speakers = german_speakers

        else:
            raise ValueError(
                f"Unknown mode: {self.mode}. "
                f"Choose from ['full60', 'mixed23', 'german40']"
            )

        for spk in selected_speakers:
            spk_path = os.path.join(self.root, spk)
            if not os.path.isdir(spk_path):
                continue

            meta = self.meta_json.get(spk, {})
            gender = meta.get("gender", "unknown")
            age = meta.get("age", "unknown")
            accent = meta.get("accent", "unknown")

            wavs = glob(os.path.join(spk_path, "*.wav"))
            for wav_path in wavs:
                digit = os.path.basename(wav_path)[0]
                prompt = (
                    f"A {age}-year-old {gender} {accent} speaker "
                    f"saying the digit {digit}."
                )
                samples.append((wav_path, prompt))

        return samples

    def get_spectrogram(self, waveform):
        _, _, Zxx = scipy.signal.stft(
            waveform,
            self.target_sample_rate,
            nperseg=self.n_fft // 2,
            noverlap=self.n_fft // 4,
            window="hann"
        )

        Zxx = Zxx[0:128, :-1]
        amplitudes = np.abs(Zxx)
        phases = np.angle(Zxx)

        amp_min, amp_max = amplitudes.min(), amplitudes.max()
        eps = 1e-10
        amplitudes = (amplitudes - amp_min) / (amp_max - amp_min + eps)

        return amplitudes * np.exp(1j * phases)

    def complex_to_2d(self, tensor):
        out = np.zeros((2, tensor.shape[0]), dtype=np.float64)
        out[0] = np.real(tensor)
        out[1] = np.imag(tensor)
        return out

    def __getitem__(self, index):
        file_path, prompt = self.samples[index]

        waveform, _ = librosa.load(
            file_path,
            sr=self.target_sample_rate,
            duration=self.duration
        )

        if self.transform:
            waveform = self.transform(waveform)

        Zxx = self.get_spectrogram(waveform)
        datapoint = self.complex_to_2d(Zxx.flatten())

        freq_bins = 128
        total_values = datapoint.shape[1]
        time_frames = total_values // freq_bins

        if time_frames == 0:
            datapoint = np.zeros((2, freq_bins, 44))
        else:
            datapoint = datapoint[:, :freq_bins * time_frames]
            datapoint = datapoint.reshape(2, freq_bins, time_frames)

            if time_frames < 44:
                pad = 44 - time_frames
                datapoint = np.pad(datapoint, ((0, 0), (0, 0), (0, pad)))
            else:
                datapoint = datapoint[:, :, :44]

        return torch.tensor(datapoint, dtype=torch.float32), prompt

    def __len__(self):
        return len(self.samples)
