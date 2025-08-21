from torch.utils.data import Dataset
from data.base import BaseData, BaseTransforms
from data.utils import extract_waveform  # keep available; we only use it as a last resort
import torch
import numpy as np
import io
import soundfile as sf


# ---- small helpers -----------------------------------------------------------

def _resample_linear(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return x.astype(np.float32, copy=False)
    n_out = int(round(len(x) * sr_out / sr_in))
    xi = np.linspace(0, len(x), n_out, endpoint=False)
    return np.interp(xi, np.arange(len(x)), x).astype(np.float32)


def _read_window_from_feature(au, frames: int, random_crop: bool):
    """
    Read audio from a HF feature (already-decoded dict or byte-backed) and
    optionally take a random window of `frames` samples.
    Returns (wav: np.float32[time], sr:int).
    """
    # Case A: already-decoded dict {"array": np.ndarray or torch.Tensor, "sampling_rate": int}
    if isinstance(au, dict) and "array" in au:
        arr = au["array"]
        if isinstance(arr, torch.Tensor):
            arr = arr.detach().cpu().numpy()
        sr = int(au.get("sampling_rate", 16000))
        wav = arr.astype(np.float32, copy=False)
        if random_crop and len(wav) > frames:
            start = np.random.randint(0, len(wav) - frames)
            wav = wav[start:start + frames]
        return wav, sr

    # Case B: byte-backed object (AudioDecoder)
    if hasattr(au, "_hf_encoded"):
        b = au._hf_encoded.get("bytes")
    elif isinstance(au, dict) and "bytes" in au:  # some stacks expose a plain dict
        b = au["bytes"]
    else:
        # very last fallback: let your existing util try
        wav = extract_waveform(au)
        sr = 16000
        return wav.astype(np.float32, copy=False), sr

    with sf.SoundFile(io.BytesIO(b)) as f:
        sr = f.samplerate
        n = len(f)
        if random_crop and n > frames:
            start = np.random.randint(0, n - frames)
            f.seek(start)
            wav = f.read(frames, dtype="float32", always_2d=False)
        else:
            wav = f.read(dtype="float32", always_2d=False)
    return wav, sr


# ---- KS1 wrapper -------------------------------------------------------------

class KS1(BaseData):
    """Speech Commands (google/speech_commands)"""

    def __init__(
        self,
        dataset,
        transforms: BaseTransforms = None,
        val_split: float = 0.0,
        seed: int = None,
        fallback_ffmpeg: bool = False,
        target_sr: int = 16000,
        duration_s: float = 1.0,
    ) -> None:
        self.dataset = dataset
        self.fallback_ffmpeg = fallback_ffmpeg
        self.transforms = transforms if transforms is not None else None
        self.train_transform = self.transforms.train_transform if self.transforms else None
        self.eval_transform = self.transforms.eval_transform if self.transforms else None
        self.target_sr = int(target_sr)
        self.duration_s = float(duration_s)
        super().__init__(dataset, val_split, seed)

    @property
    def num_classes(self): # should be 12
        # Robust: read from features instead of hardcoding
        names = self.dataset["train"].features["label"].names
        return len(names)

    def download_datasets(self):
        pass

    @property
    def train_dataset(self):
        return _KS1Dataset(
            dataset=self.dataset,
            split="train",
            transform=self.train_transform,
            fallback_ffmpeg=self.fallback_ffmpeg,
            target_sr=self.target_sr,
            duration_s=self.duration_s,
        )

    @property
    def valid_dataset(self):
        if "validation" not in self.dataset.keys():
            return None
        return _KS1Dataset(
            dataset=self.dataset,
            split="validation",
            transform=self.eval_transform,
            fallback_ffmpeg=self.fallback_ffmpeg,
            target_sr=self.target_sr,
            duration_s=self.duration_s,
        )

    @property
    def train_dataset_eval_transforms(self):
        return _KS1Dataset(
            dataset=self.dataset,
            split="train",
            transform=self.eval_transform,
            fallback_ffmpeg=self.fallback_ffmpeg,
            target_sr=self.target_sr,
            duration_s=self.duration_s,
        )

    @property
    def test_dataset(self):
        return _KS1Dataset(
            dataset=self.dataset,
            split="test",
            transform=self.eval_transform,
            fallback_ffmpeg=self.fallback_ffmpeg,
            target_sr=self.target_sr,
            duration_s=self.duration_s,
        )


class _KS1Dataset(Dataset):
    """On-the-fly loader for Speech Commands with byte-backed support."""

    def __init__(
        self,
        dataset,
        split: str = "train",
        transform=None,
        fallback_ffmpeg: bool = False,
        target_sr: int = 16000,
        duration_s: float = 1.0,
    ):
        self.split = split
        self.transform = transform
        self.fallback_ffmpeg = fallback_ffmpeg
        self.dataset = dataset[split]
        self.target_sr = int(target_sr)
        self.window = int(round(self.target_sr * float(duration_s)))

        # identify '_silence_' to apply random 1s crops only there
        self.label_names = self.dataset.features["label"].names
        self.silence_id = self.label_names.index("_silence_") if "_silence_" in self.label_names else None

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        example = self.dataset[idx]
        y = example["label"]
        audio_data = example["audio"]

        # decide cropping policy
        random_crop = (self.silence_id is not None and int(y) == self.silence_id)

        if not self.fallback_ffmpeg:
            # Workstation path: try TorchCodec first
            try:
                # HF/TorchCodec returns shape [1, T]
                arr = audio_data.get_all_samples().data
                if isinstance(arr, torch.Tensor):
                    wav = arr.squeeze(0).detach().cpu().numpy().astype(np.float32)
                else:
                    wav = np.asarray(arr, dtype=np.float32)
                sr = self.target_sr  # dataset is 16k by definition
            except Exception:
                # fall back to byte-backed read
                wav, sr = _read_window_from_feature(audio_data, self.window, random_crop)
        else:
            # Cluster path: go directly via byte-backed / already-decoded dict
            wav, sr = _read_window_from_feature(audio_data, self.window, random_crop)

        # resample if needed (rare for this dataset)
        if sr != self.target_sr:
            wav = _resample_linear(wav, sr, self.target_sr)

        # enforce exact length
        if len(wav) > self.window:
            wav = wav[:self.window]
        elif len(wav) < self.window:
            wav = np.pad(wav, (0, self.window - len(wav)), mode="constant")

        x = torch.from_numpy(wav).float().unsqueeze(0)  # [1, T] to match your previous shape

        if isinstance(y, torch.Tensor) and y.dim() > 1:
            y = y.squeeze()

        if self.transform is not None:
            x = self.transform(x)

        return x, y