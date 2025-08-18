from torch.utils.data import Dataset
from data.base import BaseData, BaseTransforms
from collections.abc import Mapping
from pathlib import Path
import os
import io
import numpy as np
import torch
import soundfile as sf
import torchaudio

KEYWORDS = ["yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go"]


# ----------------------------- helpers -----------------------------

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

def _to_fixed_length(wav: np.ndarray, L: int) -> np.ndarray:
    T = len(wav)
    if T == L:
        return wav
    if T > L:
        return wav[:L]
    out = np.zeros(L, dtype=np.float32)
    out[:T] = wav
    return out

def _read_segment_1s_ta(file_path: str, target_sr: int, deterministic: bool) -> np.ndarray:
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

# ----------------------------- public API -----------------------------

class KS1(BaseData):
    """
    KS1: 12-class keyword spotting (10 keywords + _silence_ + _unknown_).

    - soundfile-first (bytes→sf, path→sf), then torchaudio, then get_all_samples().
    - robust relative-path resolution for datasets saved to disk.
    - 1 s crops for background noise (random train, deterministic val/test).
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
    """Internal KS1 wrapper (soundfile-first with robust path resolution)."""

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

        # Build candidate roots for resolving relative audio paths
        self._root_candidates = self._build_root_candidates()
        self._path_cache: dict[str, str] = {}

    def _build_root_candidates(self):
        cands = []
        cache_files = getattr(self.dataset, "cache_files", None) or []
        for cf in cache_files:
            p = Path(cf.get("filename", "")).parent  # .../train
            for _ in range(4):  # walk a few parents
                if p and str(p) not in cands:
                    cands.append(str(p))
                p = p.parent if p else p
        # also add split root siblings we often see
        extra = []
        for base in list(cands):
            for sub in ("", "audio", "data", "files"):
                s = os.path.join(base, sub)
                if s not in cands and s not in extra:
                    extra.append(s)
        return cands + extra

    def _resolve_path(self, p: str, filename_hint: str | None = None) -> str:
        """Resolve relative path 'p' against known roots; cache hits for speed."""
        if not isinstance(p, str):
            return p
        if os.path.isabs(p) and os.path.exists(p):
            return p
        if p in self._path_cache:
            return self._path_cache[p]

        # If path has no dir component but we have a 'file' column hint, prefer that.
        rel = filename_hint if (filename_hint and os.sep not in p) else p

        for base in self._root_candidates:
            cand = os.path.join(base, rel)
            if os.path.exists(cand):
                self._path_cache[p] = cand
                return cand
            # also try joining with the dir part of hint if present
            if filename_hint and os.sep in filename_hint:
                cand2 = os.path.join(base, filename_hint)
                if os.path.exists(cand2):
                    self._path_cache[p] = cand2
                    return cand2
        # give back original; downstream will likely fail, but we tried
        self._path_cache[p] = p
        return p

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        ex = self.dataset[idx]  # single access
        audio = ex["audio"]
        y_idx = int(ex["label"])
        label_str = self._label_names[y_idx]

        # Hints for resolving paths when only a filename is present
        file_hint = ex.get("file", None) if isinstance(ex, Mapping) else None

        # Detect silence/background via label or path hint
        path_hint = audio.get("path", None) if isinstance(audio, Mapping) else None
        is_noise = (label_str.lower() in {"_silence_", "silence"}) or (
            isinstance(path_hint, str) and "_background_noise_" in path_hint
        )
        deterministic = (self.split != "train")

        # If mapping has only a bare filename, inject the 'file' hint to help resolution
        if isinstance(audio, Mapping) and "path" in audio and isinstance(audio["path"], str):
            if os.sep not in audio["path"] and isinstance(file_hint, str):
                audio = dict(audio)
                audio["path"] = file_hint

        # --- decode ---
        if self.fallback_ffmpeg:
            wav = self._decode_fallback(audio, is_noise, deterministic, file_hint)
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

        if self.fixed_length:
            wav = _to_fixed_length(wav, self._one_sec)

        x = torch.from_numpy(wav).unsqueeze(0)  # [1, T] float32

        # KS1 mapping: keywords→0..9, silence→10, unknown→11
        if is_noise:
            y = self._silence_id
        else:
            y = self._kw_to_id.get(label_str, self._unknown_id)
        y = torch.as_tensor(y, dtype=torch.long)

        if self.transform is not None:
            x = self.transform(x)
        return x, y

    # ---- robust fallback decoder (soundfile → torchaudio → get_all_samples) ----
    def _decode_fallback(self, audio_obj, is_noise: bool, deterministic: bool, file_hint: str | None):
        one_sec = self._one_sec

        # (1) Mapping with array/path
        if isinstance(audio_obj, Mapping):
            if "array" in audio_obj:
                wav = _mono_np(np.asarray(audio_obj["array"]))
                sr = int(audio_obj.get("sampling_rate", self.target_sr))
                wav = _resample_np(wav, sr, self.target_sr)
                if is_noise and len(wav) > one_sec:
                    start = 0 if deterministic else np.random.randint(0, len(wav) - one_sec + 1)
                    wav = wav[start:start + one_sec]
                return wav

            if "path" in audio_obj:
                file_path = self._resolve_path(audio_obj["path"], filename_hint=file_hint)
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
                    return _resample_np(wav, rr, self.target_sr)
                except Exception:
                    # soundfile failed → torchaudio fallback
                    try:
                        if is_noise:
                            return _read_segment_1s_ta(file_path, self.target_sr, deterministic)
                        w, rr = torchaudio.load(file_path)
                        w = w.mean(0) if w.size(0) > 1 else w.squeeze(0)
                        if rr != self.target_sr:
                            w = torchaudio.functional.resample(w, rr, self.target_sr)
                        return w.cpu().numpy().astype(np.float32, copy=False)
                    except Exception:
                        pass  # fall through to get_all_samples (if available)

        # (2) TorchCodec with _hf_encoded bytes/path
        if hasattr(audio_obj, "_hf_encoded"):
            enc = audio_obj._hf_encoded
            if "bytes" in enc:
                try:
                    wav, sr = sf.read(io.BytesIO(enc["bytes"]), dtype="float32", always_2d=False)
                    wav = _mono_np(wav)
                    wav = _resample_np(wav, sr, self.target_sr)
                    if is_noise and len(wav) > one_sec:
                        start = 0 if deterministic else np.random.randint(0, len(wav) - one_sec + 1)
                        wav = wav[start:start + one_sec]
                    return wav
                except Exception:
                    pass

            if "path" in enc:
                file_path = self._resolve_path(enc["path"], filename_hint=file_hint)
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
                    return _resample_np(wav, rr, self.target_sr)
                except Exception:
                    try:
                        if is_noise:
                            return _read_segment_1s_ta(file_path, self.target_sr, deterministic)
                        w, rr = torchaudio.load(file_path)
                        w = w.mean(0) if w.size(0) > 1 else w.squeeze(0)
                        if rr != self.target_sr:
                            w = torchaudio.functional.resample(w, rr, self.target_sr)
                        return w.cpu().numpy().astype(np.float32, copy=False)
                    except Exception:
                        pass

        # (3) Ultimate fallback: TorchCodec.get_all_samples()
        if hasattr(audio_obj, "get_all_samples"):
            data = audio_obj.get_all_samples().data  # [C,T] or [T]
            sr_tc = getattr(audio_obj, "sampling_rate", self.target_sr)
            if data.ndim == 2:
                data = data.mean(dim=0)
            wav = data.to(torch.float32).cpu().numpy()
            if sr_tc != self.target_sr:
                wav = _resample_np(wav, sr_tc, self.target_sr)
            if is_noise and len(wav) > one_sec:
                start = 0 if deterministic else np.random.randint(0, len(wav) - one_sec + 1)
                wav = wav[start:start + one_sec]
            return wav