from torch.utils.data import Dataset
from data.base import BaseData, BaseTransforms
from collections.abc import Mapping
import torch
import numpy as np
import io
import soundfile as sf
import torchaudio

KEYWORDS = ["yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go"]


# ----------------------------- helpers -----------------------------

def _mono_np(arr: np.ndarray) -> np.ndarray:
    """Mix to mono and ensure float32 numpy array."""
    if arr.ndim == 1:
        return arr.astype(np.float32, copy=False)
    # (C,T) or (T,C)
    if arr.shape[0] < arr.shape[1]:
        return arr.mean(axis=0, dtype=np.float32)
    else:
        return arr.mean(axis=1, dtype=np.float32)

def _resample_np(wav: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample with torchaudio; input/return are numpy float32."""
    if orig_sr == target_sr:
        return wav.astype(np.float32, copy=False)
    t = torch.from_numpy(wav.astype(np.float32))
    t = torchaudio.functional.resample(t, orig_sr, target_sr)
    return t.cpu().numpy()

def _to_fixed_length(wav: np.ndarray, L: int) -> np.ndarray:
    """Crop/pad to exact length L (in samples)."""
    T = len(wav)
    if T == L:
        return wav
    if T > L:
        return wav[:L]
    out = np.zeros(L, dtype=np.float32)
    out[:T] = wav
    return out

def _read_segment_1s_ta(file_path: str, target_sr: int, deterministic: bool) -> np.ndarray:
    """Fast 1s read with torchaudio (fallback when soundfile fails)."""
    info = torchaudio.info(file_path)
    sr = info.sample_rate
    total = info.num_frames
    seg = max(sr, 1)
    if total <= seg:
        w, rr = torchaudio.load(file_path)  # [C,T]
        w = w.mean(0) if w.size(0) > 1 else w.squeeze(0)
        w = torchaudio.functional.resample(w, rr, target_sr) if rr != target_sr else w
        return w.cpu().numpy().astype(np.float32, copy=False)
    off = 0 if deterministic else np.random.randint(0, total - seg + 1)
    w, rr = torchaudio.load(file_path, frame_offset=off, num_frames=seg)  # [C,seg]
    w = w.mean(0) if w.size(0) > 1 else w.squeeze(0)
    w = torchaudio.functional.resample(w, rr, target_sr) if rr != target_sr else w
    return w.cpu().numpy().astype(np.float32, copy=False)

def _decode_hf_audio(audio_obj,
                     target_sr: int,
                     is_noise: bool,
                     one_sec: int,
                     deterministic: bool) -> np.ndarray:
    """
    Robust decoder for fallback_ffmpeg=True.

    Tries, in order:
      (A) Mapping with {"array"}          (decode=True)
      (B) Mapping with {"path"}           (decode=False; sf 1s segment for noise; TA fallback)
      (C) TorchCodec with _hf_encoded[...] (bytes or path via sf; TA fallback for path)
      (D) TorchCodec get_all_samples()     (ultimate fallback)
    """
    # A) Mapping (dict-like)
    if isinstance(audio_obj, Mapping):
        if "array" in audio_obj:
            wav = _mono_np(np.asarray(audio_obj["array"]))
            sr = int(audio_obj.get("sampling_rate", target_sr))
            wav = _resample_np(wav, sr, target_sr)
            if is_noise and len(wav) > one_sec:
                start = 0 if deterministic else np.random.randint(0, len(wav) - one_sec + 1)
                wav = wav[start:start + one_sec]
            return wav

        if "path" in audio_obj:
            file_path = audio_obj["path"]
            # Prefer soundfile; on failure, fall back to torchaudio
            try:
                if is_noise:
                    info = sf.info(file_path)
                    sr, total = info.samplerate, info.frames
                    seg = max(sr, 1)
                    if total > seg:
                        startf = 0 if deterministic else np.random.randint(0, total - seg + 1)
                        wav, rr = sf.read(file_path, start=startf, frames=seg, dtype="float32", always_2d=False)
                    else:
                        wav, rr = sf.read(file_path, dtype="float32", always_2d=False)
                else:
                    wav, rr = sf.read(file_path, dtype="float32", always_2d=False)
                wav = _mono_np(wav)
                return _resample_np(wav, rr, target_sr)
            except Exception:
                # soundfile failed → torchaudio fallback
                if is_noise:
                    return _read_segment_1s_ta(file_path, target_sr, deterministic)
                w, rr = torchaudio.load(file_path)
                w = w.mean(0) if w.size(0) > 1 else w.squeeze(0)
                if rr != target_sr:
                    w = torchaudio.functional.resample(w, rr, target_sr)
                return w.cpu().numpy().astype(np.float32, copy=False)

    # B) TorchCodec with _hf_encoded
    if hasattr(audio_obj, "_hf_encoded"):
        enc = audio_obj._hf_encoded
        if "bytes" in enc:
            try:
                wav, sr = sf.read(io.BytesIO(enc["bytes"]), dtype="float32", always_2d=False)
                wav = _mono_np(wav)
                wav = _resample_np(wav, sr, target_sr)
                if is_noise and len(wav) > one_sec:
                    start = 0 if deterministic else np.random.randint(0, len(wav) - one_sec + 1)
                    wav = wav[start:start + one_sec]
                return wav
            except Exception:
                # Fall back to get_all_samples below
                pass

        if "path" in enc:
            file_path = enc["path"]
            try:
                if is_noise:
                    info = sf.info(file_path)
                    sr, total = info.samplerate, info.frames
                    seg = max(sr, 1)
                    if total > seg:
                        startf = 0 if deterministic else np.random.randint(0, total - seg + 1)
                        wav, rr = sf.read(file_path, start=startf, frames=seg, dtype="float32", always_2d=False)
                    else:
                        wav, rr = sf.read(file_path, dtype="float32", always_2d=False)
                else:
                    wav, rr = sf.read(file_path, dtype="float32", always_2d=False)
                wav = _mono_np(wav)
                return _resample_np(wav, rr, target_sr)
            except Exception:
                # soundfile failed → torchaudio fallback for path
                if is_noise:
                    return _read_segment_1s_ta(file_path, target_sr, deterministic)
                w, rr = torchaudio.load(file_path)
                w = w.mean(0) if w.size(0) > 1 else w.squeeze(0)
                if rr != target_sr:
                    w = torchaudio.functional.resample(w, rr, target_sr)
                return w.cpu().numpy().astype(np.float32, copy=False)

    # C) Ultimate fallback: TorchCodec get_all_samples()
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

    raise ValueError(f"KS1 fallback: audio object not decodable (type={type(audio_obj)})")


# ----------------------------- public API -----------------------------

class KS1(BaseData):
    """
    KS1: 12-class keyword spotting (10 keywords + _silence_ + _unknown_).

    - Primary decode via soundfile (bytes→sf, path→sf).
    - If soundfile fails on the cluster (libsndfile error), fall back to torchaudio / get_all_samples().
    - Background noise/silence is cropped to 1 s (random train, deterministic val/test).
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
    """Internal KS1 wrapper (soundfile-first, with robust fallbacks)."""

    def __init__(self,
                 dataset,
                 split: str,
                 transform,
                 fallback_ffmpeg: bool,
                 target_sr: int,
                 fixed_length: bool):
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
        self._one_sec = target_sr  # expected length in samples

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        # Single access to avoid double decode
        ex = self.dataset[idx]
        audio = ex["audio"]
        y_idx = int(ex["label"])
        label_str = self._label_names[y_idx]

        # Detect silence/background either via label or path hint
        path_hint = audio.get("path", None) if isinstance(audio, Mapping) else None
        is_noise = (label_str.lower() in {"_silence_", "silence"}) or (
            isinstance(path_hint, str) and "_background_noise_" in path_hint
        )
        deterministic = (self.split != "train")

        # --- decode ---
        if self.fallback_ffmpeg:
            wav = _decode_hf_audio(audio, self.target_sr, is_noise, self._one_sec, deterministic)
        else:
            # TorchCodec fast path (workstation)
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

        # Final crop/pad
        if self.fixed_length:
            wav = _to_fixed_length(wav, self._one_sec)

        x = torch.from_numpy(wav).unsqueeze(0)  # [1, T] float32

        # KS1 label mapping: keywords→0..9, silence→10, unknown→11
        if is_noise:
            y = self._silence_id
        else:
            y = self._kw_to_id.get(label_str, self._unknown_id)
        y = torch.as_tensor(y, dtype=torch.long)

        if self.transform is not None:
            x = self.transform(x)

        return x, y