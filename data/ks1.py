from torch.utils.data import Dataset
from data.base import BaseData, BaseTransforms
import torch
import numpy as np
import io
import soundfile as sf
import torchaudio

KEYWORDS = ["yes","no","up","down","left","right","on","off","stop","go"]

def _to_fixed_length(wav: np.ndarray, L: int) -> np.ndarray:
    T = len(wav)
    if T == L:
        return wav
    if T > L:
        return wav[:L]
    out = np.zeros(L, dtype=np.float32)
    out[:T] = wav
    return out

def _mono_np(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 1:
        return arr.astype(np.float32, copy=False)
    # (C,T) or (T,C)
    if arr.shape[0] < arr.shape[1]:
        return arr.mean(axis=0, dtype=np.float32)
    else:
        return arr.mean(axis=1, dtype=np.float32)

def _resample_np(wav: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return wav.astype(np.float32, copy=False)
    t = torch.from_numpy(wav.astype(np.float32))
    t = torchaudio.functional.resample(t, orig_sr, target_sr)
    return t.cpu().numpy()

def _read_sf_bytes_or_path_or_torchcodec(audio_obj, target_sr: int,
                                         is_noise: bool, one_sec: int,
                                         deterministic: bool) -> np.ndarray:
    """
    Robust decoder for fallback_ffmpeg=True:
      1) If HF provided bytes → soundfile.read(BytesIO)
      2) Else if HF provided path  → soundfile.read(path) (with 1s segment for noise)
      3) Else if TorchCodec provides get_all_samples() → use it (last resort)
    """
    # 1) bytes
    if hasattr(audio_obj, "_hf_encoded") and "bytes" in audio_obj._hf_encoded:
        audio_bytes = audio_obj._hf_encoded["bytes"]
        wav, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=False)
        wav = _mono_np(wav)
        wav = _resample_np(wav, sr, target_sr)
        if is_noise and len(wav) > one_sec:
            start = 0 if deterministic else np.random.randint(0, len(wav) - one_sec + 1)
            wav = wav[start:start + one_sec]
        return wav

    # 2) path
    if hasattr(audio_obj, "_hf_encoded") and "path" in audio_obj._hf_encoded:
        file_path = audio_obj._hf_encoded["path"]
        if is_noise:
            info = sf.info(file_path)
            orig_sr, total = info.samplerate, info.frames
            seg = max(orig_sr, 1)
            if total > seg:
                start_frame = 0 if deterministic else np.random.randint(0, total - seg + 1)
                wav, sr = sf.read(file_path, start=start_frame, frames=seg, dtype="float32", always_2d=False)
            else:
                wav, sr = sf.read(file_path, dtype="float32", always_2d=False)
        else:
            wav, sr = sf.read(file_path, dtype="float32", always_2d=False)
        wav = _mono_np(wav)
        wav = _resample_np(wav, sr, target_sr)
        return wav

    # 3) TorchCodec without _hf_encoded → use get_all_samples() as the ultimate fallback
    if hasattr(audio_obj, "get_all_samples"):
        data = audio_obj.get_all_samples().data  # [C,T] or [T]
        sr_tc = getattr(audio_obj, "sampling_rate", target_sr)
        if data.ndim == 2:
            data = data.mean(dim=0)
        wav = data.to(torch.float32).cpu().numpy()
        if sr_tc != target_sr:
            wav = _resample_np(wav, sr_tc, target_sr)
        if is_noise and len(wav) > one_sec:
            start = 0 if deterministic else np.random.randint(0, len(wav) - one_sec + 1)
            wav = wav[start:start + one_sec]
        return wav

    # If you really want to enforce the exact extract_waveform path, you can import and try it here.
    raise ValueError("KS1 fallback: audio object has neither bytes/path nor get_all_samples().")

class KS1(BaseData):
    """
    KS1: 12-class KWS (10 keywords + _silence_ + _unknown_).
    Uses soundfile in fallback path (bytes→sf, path→sf). Slices noise to 1 s.
    """
    def __init__(self,
                 dataset,
                 transforms: BaseTransforms = None,
                 val_split: float = 0.0,
                 seed: int = None,
                 fallback_ffmpeg: bool = False,
                 target_sr: int = 16_000,
                 fixed_length: bool = True) -> None:
        self.dataset = dataset
        self.fallback_ffmpeg = fallback_ffmpeg
        self.transforms = transforms if transforms is not None else None
        self.train_transform = self.transforms.train_transform if self.transforms else None
        self.eval_transform = self.transforms.eval_transform if self.transforms else None
        self.target_sr = target_sr
        self.fixed_length = fixed_length
        super().__init__(dataset, val_split, seed)

    @property
    def num_classes(self):
        return 12

    @property
    def class_names(self):
        return KEYWORDS + ["_silence_", "_unknown_"]

    def download_datasets(self):
        pass

    @property
    def train_dataset(self):
        return _KS1Dataset(self.dataset, "train", self.train_transform,
                           self.fallback_ffmpeg, self.target_sr, self.fixed_length)

    @property
    def valid_dataset(self):
        if "validation" not in self.dataset.keys():
            return None
        return _KS1Dataset(self.dataset, "validation", self.eval_transform,
                           self.fallback_ffmpeg, self.target_sr, self.fixed_length)

    @property
    def train_dataset_eval_transforms(self):
        return _KS1Dataset(self.dataset, "train", self.eval_transform,
                           self.fallback_ffmpeg, self.target_sr, self.fixed_length)

    @property
    def test_dataset(self):
        return _KS1Dataset(self.dataset, "test", self.eval_transform,
                           self.fallback_ffmpeg, self.target_sr, self.fixed_length)

class _KS1Dataset(Dataset):
    """Internal KS1 wrapper (soundfile fallback + TorchCodec fallback)."""
    def __init__(self, dataset, split: str, transform, fallback_ffmpeg: bool,
                 target_sr: int, fixed_length: bool):
        self.dataset = dataset[split]
        self.split = split
        self.transform = transform
        self.fallback_ffmpeg = fallback_ffmpeg
        self.target_sr = target_sr
        self.fixed_length = fixed_length
        self._label_names = self.dataset.features["label"].names
        self._kw_to_id = {w: i for i, w in enumerate(KEYWORDS)}
        self._silence_id = 10
        self._unknown_id = 11
        self._one_sec = target_sr

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        ex = self.dataset[idx]  # single access
        audio = ex["audio"]
        y_idx = int(ex["label"])
        label_str = self._label_names[y_idx]

        # detect silence/background by label or path hint
        path_hint = audio.get("path", None) if isinstance(audio, dict) else None
        is_noise = (label_str.lower() in {"_silence_", "silence"}) or (
            isinstance(path_hint, str) and "_background_noise_" in path_hint
        )
        deterministic = (self.split != "train")

        # --- decode paths ---
        if self.fallback_ffmpeg:
            if isinstance(audio, dict) and "array" in audio:
                # decode=True case
                arr = np.asarray(audio["array"])
                sr = int(audio.get("sampling_rate", self.target_sr))
                wav = _mono_np(arr)
                wav = _resample_np(wav, sr, self.target_sr)
                if is_noise and len(wav) > self._one_sec:
                    start = 0 if deterministic else np.random.randint(0, len(wav) - self._one_sec + 1)
                    wav = wav[start:start + self._one_sec]
            elif isinstance(audio, dict) and "path" in audio:
                # decode=False case, fast 1s read via soundfile
                file_path = audio["path"]
                if is_noise:
                    info = sf.info(file_path)
                    orig_sr, total = info.samplerate, info.frames
                    seg = max(orig_sr, 1)
                    if total > seg:
                        start_frame = 0 if deterministic else np.random.randint(0, total - seg + 1)
                        wav, sr = sf.read(file_path, start=start_frame, frames=seg, dtype="float32", always_2d=False)
                    else:
                        wav, sr = sf.read(file_path, dtype="float32", always_2d=False)
                else:
                    wav, sr = sf.read(file_path, dtype="float32", always_2d=False)
                wav = _mono_np(wav)
                wav = _resample_np(wav, sr, self.target_sr)
            else:
                # TorchCodec-like object: try bytes/path; if absent, fall back to get_all_samples()
                wav = _read_sf_bytes_or_path_or_torchcodec(audio, self.target_sr,
                                                           is_noise, self._one_sec, deterministic)
        else:
            # Workstation, TorchCodec fast path
            data = audio.get_all_samples().data  # [C,T] or [T]
            sr_tc = getattr(audio, "sampling_rate", self.target_sr)
            if data.ndim == 2:
                data = data.mean(dim=0)
            wav = data.to(torch.float32).cpu().numpy()
            if sr_tc != self.target_sr:
                wav = _resample_np(wav, sr_tc, self.target_sr)
            if is_noise and len(wav) > self._one_sec:
                start = 0 if deterministic else np.random.randint(0, len(wav) - self._one_sec + 1)
                wav = wav[start:start + self._one_sec]

        if self.fixed_length:
            wav = _to_fixed_length(wav, self._one_sec)

        x = torch.from_numpy(wav).unsqueeze(0)  # [1, T]

        # KS1 mapping: keywords→0..9, silence→10, unknown→11
        if is_noise:
            y = self._silence_id
        else:
            y = self._kw_to_id.get(label_str, self._unknown_id)
        y = torch.as_tensor(y, dtype=torch.long)

        if self.transform is not None:
            x = self.transform(x)
        return x, y