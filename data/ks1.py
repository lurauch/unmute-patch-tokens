from torch.utils.data import Dataset
from data.base import BaseData, BaseTransforms
import torch
import numpy as np
import soundfile as sf
import torchaudio

# Conventional 10 target keywords (KWS-12 protocol)
KEYWORDS = ["yes","no","up","down","left","right","on","off","stop","go"]

def _resample_np(wav_np: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return wav_np.astype(np.float32, copy=False)
    wav_t = torch.from_numpy(wav_np.astype(np.float32))
    wav_t = torchaudio.functional.resample(wav_t, orig_sr, target_sr)
    return wav_t.numpy()

def _read_mono_full(path: str, target_sr: int) -> np.ndarray:
    wav, sr = sf.read(path, dtype="float32", always_2d=False)
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    return _resample_np(wav, sr, target_sr)

def _read_mono_segment_1s(path: str, target_sr: int) -> np.ndarray:
    """Read ~1 second segment WITHOUT loading whole file."""
    info = sf.info(path)
    orig_sr = info.samplerate
    total = info.frames
    seg = max(orig_sr, 1)
    if total <= seg:
        # File shorter than 1s; fall back to full read & pad later.
        return _read_mono_full(path, target_sr)
    start = np.random.randint(0, total - seg + 1)
    wav, sr = sf.read(path, start=start, frames=seg, dtype="float32", always_2d=False)
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    return _resample_np(wav, sr, target_sr)

def _ensure_mono_sr_from_array(arr: np.ndarray, sr: int, target_sr: int) -> np.ndarray:
    if arr.ndim == 2:
        # Heuristic: average channels
        if arr.shape[0] > arr.shape[1]:
            arr = arr.mean(axis=1)
        else:
            arr = arr.mean(axis=0)
    return _resample_np(arr, sr, target_sr)

class KS1(BaseData):
    """
    KS1: 12-class keyword spotting (10 keywords + _silence_ + _unknown_).
    Background noise is in '_background_noise_' folder; we slice 1s segments by default.
    """
    def __init__(self,
                 dataset,
                 transforms: BaseTransforms = None,
                 val_split: float = 0.0,
                 seed: int = None,
                 target_sr: int = 16_000,
                 silence_policy: str = "slice",  # {"slice","skip"}; "skip" = zeroed 1s (fast)
                 fixed_length: bool = True) -> None:
        self.dataset = dataset
        self.transforms = transforms if transforms is not None else None
        self.train_transform = self.transforms.train_transform if self.transforms else None
        self.eval_transform = self.transforms.eval_transform if self.transforms else None
        self.target_sr = target_sr
        self.silence_policy = silence_policy
        self.fixed_length = fixed_length
        super().__init__(dataset, val_split, seed)

    @property
    def num_classes(self):
        return 12  # 10 keywords + silence + unknown

    @property
    def class_names(self):
        return KEYWORDS + ["_silence_", "_unknown_"]

    def download_datasets(self):
        pass

    @property
    def train_dataset(self):
        return _KS1Dataset(self.dataset, "train", self.train_transform,
                           self.target_sr, self.silence_policy, self.fixed_length)

    @property
    def valid_dataset(self):
        if "validation" not in self.dataset.keys():
            return None
        return _KS1Dataset(self.dataset, "validation", self.eval_transform,
                           self.target_sr, self.silence_policy, self.fixed_length)

    @property
    def train_dataset_eval_transforms(self):
        return _KS1Dataset(self.dataset, "train", self.eval_transform,
                           self.target_sr, self.silence_policy, self.fixed_length)

    @property
    def test_dataset(self):
        return _KS1Dataset(self.dataset, "test", self.eval_transform,
                           self.target_sr, self.silence_policy, self.fixed_length)

class _KS1Dataset(Dataset):
    """
    Internal KS1 wrapper.
    - Single index → single decode.
    - Works with HF Audio decode=True (dict with 'array') or decode=False (dict with 'path').
    - Slices long background-noise files into 1s segments via start/frames to avoid full decode.
    """
    def __init__(self, dataset, split: str, transform, target_sr: int,
                 silence_policy: str, fixed_length: bool):
        self.dataset = dataset[split]
        self.split = split
        self.transform = transform
        self.target_sr = target_sr
        self.silence_policy = silence_policy
        self.fixed_length = fixed_length
        self._label_names = self.dataset.features["label"].names
        self._kw_to_id = {w: i for i, w in enumerate(KEYWORDS)}
        self._silence_id = 10
        self._unknown_id = 11

    def __len__(self):
        return len(self.dataset)

    def _to_fixed_length(self, wav: np.ndarray) -> np.ndarray:
        L = self.target_sr
        if len(wav) == L:
            return wav
        if len(wav) > L:
            return wav[:L]
        out = np.zeros(L, dtype=np.float32)
        out[:len(wav)] = wav
        return out

    def __getitem__(self, idx):
        ex = self.dataset[idx]  # single access
        audio = ex["audio"]
        y_int = int(ex["label"])
        label_str = self._label_names[y_int]

        # Detect background noise
        path = None
        if isinstance(audio, dict):
            path = audio.get("path", None)
            arr = audio.get("array", None)
            sr = audio.get("sampling_rate", self.target_sr)
        else:
            # TorchCodec or other object; try to get a path-like view
            arr, sr = None, None
            try:
                path = audio["path"]  # if mapping-like
            except Exception:
                path = None

        is_noise = (path is not None and "_background_noise_" in path) or (label_str in {"_silence_", "silence"})

        # Read audio
        if is_noise:
            if self.silence_policy == "skip":
                # do not touch disk: synthesize 1s of zeros
                wav = np.zeros(self.target_sr, dtype=np.float32)
            else:
                # fast 1s segment read if we have a path; otherwise fall back to array/full
                if path is not None:
                    wav = _read_mono_segment_1s(path, self.target_sr)
                elif isinstance(audio, dict) and arr is not None:
                    wav = _ensure_mono_sr_from_array(np.asarray(arr), sr, self.target_sr)
                    # slice 1s if longer
                    if len(wav) > self.target_sr:
                        start = np.random.randint(0, len(wav) - self.target_sr + 1)
                        wav = wav[start:start + self.target_sr]
                else:
                    # last resort: try full read through TorchCodec
                    try:
                        data = audio.get_all_samples().data  # [C, T] or [T]
                        sr_tc = getattr(audio, "sampling_rate", self.target_sr)
                        if data.ndim == 2:
                            data = data.mean(dim=0)
                        wav = _resample_np(data.cpu().numpy(), sr_tc, self.target_sr)
                        if len(wav) > self.target_sr:
                            start = np.random.randint(0, len(wav) - self.target_sr + 1)
                            wav = wav[start:start + self.target_sr]
                    except Exception:
                        # give up gracefully
                        wav = np.zeros(self.target_sr, dtype=np.float32)
        else:
            if isinstance(audio, dict):
                if "array" in audio and audio["array"] is not None:
                    wav = _ensure_mono_sr_from_array(np.asarray(audio["array"]),
                                                     audio.get("sampling_rate", self.target_sr),
                                                     self.target_sr)
                elif "path" in audio and audio["path"] is not None:
                    wav = _read_mono_full(audio["path"], self.target_sr)
                else:
                    raise RuntimeError("Audio dict has neither 'array' nor 'path'.")
            else:
                if path is not None:
                    wav = _read_mono_full(path, self.target_sr)
                else:
                    data = audio.get_all_samples().data
                    sr_tc = getattr(audio, "sampling_rate", self.target_sr)
                    if data.ndim == 2:
                        data = data.mean(dim=0)
                    wav = _resample_np(data.cpu().numpy(), sr_tc, self.target_sr)

        if self.fixed_length:
            wav = self._to_fixed_length(wav)

        x = torch.from_numpy(wav).unsqueeze(0)  # [1, T]

        # KS1 mapping: keywords → 0..9, silence → 10, unknown → 11
        if is_noise:
            y = self._silence_id
        else:
            y = self._kw_to_id.get(label_str, self._unknown_id)
        y = torch.as_tensor(y, dtype=torch.long)

        if self.transform is not None:
            x = self.transform(x)
        return x, y