from torch.utils.data import Dataset
from data.base import BaseData, BaseTransforms
import torch
import numpy as np
import torchaudio

# Conventional 10 target keywords (KWS-12 protocol)
KEYWORDS = ["yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go"]


def _to_float32_np(t: torch.Tensor) -> np.ndarray:
    # t: [C, T] or [T]
    if t.dtype != torch.float32:
        t = t.to(torch.float32)
    return t.cpu().numpy()


def _mix_mono(wave: torch.Tensor) -> torch.Tensor:
    # wave: [C, T] or [T]
    if wave.ndim == 1:
        return wave
    if wave.size(0) == 1:
        return wave[0]
    return wave.mean(dim=0)  # [T]


def _resample_if_needed(wave_mono: torch.Tensor, sr: int, target_sr: int) -> torch.Tensor:
    if sr == target_sr:
        return wave_mono
    return torchaudio.functional.resample(wave_mono, sr, target_sr)


def _load_full_torchaudio(path: str, target_sr: int) -> np.ndarray:
    # Robust full read via torchaudio
    wave, sr = torchaudio.load(path)  # [C, T], int16/float
    wave = _mix_mono(wave)            # [T]
    wave = _resample_if_needed(wave, sr, target_sr)
    return _to_float32_np(wave)       # [T], float32


def _load_segment_1s_torchaudio(path: str, target_sr: int, deterministic: bool) -> np.ndarray:
    # Read ~1s without loading the whole file (fast)
    info = torchaudio.info(path)
    sr = info.sample_rate
    total = info.num_frames
    seg = max(sr, 1)

    if total <= seg:
        # Short file: fall back to full read, pad later
        return _load_full_torchaudio(path, target_sr)

    if deterministic:
        frame_offset = 0
    else:
        frame_offset = np.random.randint(0, total - seg + 1)

    wave, _ = torchaudio.load(path, frame_offset=frame_offset, num_frames=seg)  # [C, seg]
    wave = _mix_mono(wave)                          # [seg]
    wave = _resample_if_needed(wave, sr, target_sr) # [~target_sr]
    return _to_float32_np(wave)


def _ensure_from_array(arr: np.ndarray, sr: int, target_sr: int) -> np.ndarray:
    # Accepts HF-provided array; mixes to mono and resamples with torchaudio
    t = torch.from_numpy(arr)
    if t.ndim == 2:
        if t.size(0) > t.size(1):
            t = t.mean(dim=1)
        else:
            t = t.mean(dim=0)
    t = t.to(torch.float32)
    t = _resample_if_needed(t, sr, target_sr)
    return _to_float32_np(t)


class KS1(BaseData):
    """
    KS1: 12-class keyword spotting (10 keywords + _silence_ + _unknown_).
    Background noise from '_background_noise_' is sliced into 1s windows by default.
    """

    def __init__(
        self,
        dataset,
        transforms: BaseTransforms = None,
        val_split: float = 0.0,
        seed: int = None,
        target_sr: int = 16_000,
        silence_policy: str = "slice",  # {"slice","skip"}
        fixed_length: bool = True,
        fallback_ffmpeg: bool = False,  # kept for API compatibility; unused here
    ) -> None:
        self.dataset = dataset
        self.transforms = transforms if transforms is not None else None
        self.train_transform = self.transforms.train_transform if self.transforms else None
        self.eval_transform = self.transforms.eval_transform if self.transforms else None
        self.target_sr = target_sr
        self.silence_policy = silence_policy
        self.fixed_length = fixed_length
        self.fallback_ffmpeg = fallback_ffmpeg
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
        return _KS1Dataset(
            dataset=self.dataset,
            split="train",
            transform=self.train_transform,
            target_sr=self.target_sr,
            silence_policy=self.silence_policy,
            fixed_length=self.fixed_length,
        )

    @property
    def valid_dataset(self):
        if "validation" not in self.dataset.keys():
            return None
        return _KS1Dataset(
            dataset=self.dataset,
            split="validation",
            transform=self.eval_transform,
            target_sr=self.target_sr,
            silence_policy=self.silence_policy,
            fixed_length=self.fixed_length,
        )

    @property
    def train_dataset_eval_transforms(self):
        return _KS1Dataset(
            dataset=self.dataset,
            split="train",
            transform=self.eval_transform,
            target_sr=self.target_sr,
            silence_policy=self.silence_policy,
            fixed_length=self.fixed_length,
        )

    @property
    def test_dataset(self):
        return _KS1Dataset(
            dataset=self.dataset,
            split="test",
            transform=self.eval_transform,
            target_sr=self.target_sr,
            silence_policy=self.silence_policy,
            fixed_length=self.fixed_length,
        )


class _KS1Dataset(Dataset):
    """
    Internal KS1 wrapper using torchaudio only (no libsndfile dependency).
    - Single index → single decode
    - Works with HF Audio decode=True/False (prefers 'path'; falls back to provided array / TorchCodec)
    - Background noise handled by fast 1s segment reads
    """

    def __init__(self, dataset, split: str, transform, target_sr: int, silence_policy: str, fixed_length: bool):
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
        T = len(wav)
        if T == L:
            return wav
        if T > L:
            return wav[:L]
        out = np.zeros(L, dtype=np.float32)
        out[:T] = wav
        return out

    def __getitem__(self, idx):
        ex = self.dataset[idx]  # single access
        audio = ex["audio"]
        y_int = int(ex["label"])
        label_str = self._label_names[y_int]

        # Try to recover a filesystem path (best for speed); else use array
        path, arr, sr = None, None, self.target_sr
        if isinstance(audio, dict):
            path = audio.get("path", None)
            arr = audio.get("array", None)
            sr = audio.get("sampling_rate", self.target_sr)
        else:
            # Some HF Audio objects expose mapping-like path; ignore if not available
            try:
                path = audio["path"]  # type: ignore[index]
            except Exception:
                path = None

        # Detect background noise
        is_noise = (path is not None and "_background_noise_" in path) or (label_str in {"_silence_", "silence"})

        # Train = random slice; Val/Test = deterministic slice (start=0)
        deterministic = (self.split != "train")

        # Read audio
        if is_noise:
            if self.silence_policy == "skip":
                wav = np.zeros(self.target_sr, dtype=np.float32)
            else:
                if path is not None:
                    wav = _load_segment_1s_torchaudio(path, self.target_sr, deterministic)
                elif arr is not None:
                    wav = _ensure_from_array(np.asarray(arr), sr, self.target_sr)
                    if len(wav) > self.target_sr:
                        start = 0 if deterministic else np.random.randint(0, len(wav) - self.target_sr + 1)
                        wav = wav[start : start + self.target_sr]
                else:
                    # Last resort: try TorchCodec-style object
                    try:
                        data = audio.get_all_samples().data  # [C, T] or [T]
                        sr_tc = getattr(audio, "sampling_rate", self.target_sr)
                        if data.ndim == 2:
                            data = data.mean(dim=0)
                        wave = data.to(torch.float32)
                        wave = _resample_if_needed(wave, sr_tc, self.target_sr)
                        wav = _to_float32_np(wave)
                        if len(wav) > self.target_sr:
                            start = 0 if deterministic else np.random.randint(0, len(wav) - self.target_sr + 1)
                            wav = wav[start : start + self.target_sr]
                    except Exception:
                        wav = np.zeros(self.target_sr, dtype=np.float32)
        else:
            if path is not None:
                wav = _load_full_torchaudio(path, self.target_sr)
            elif arr is not None:
                wav = _ensure_from_array(np.asarray(arr), sr, self.target_sr)
            else:
                # TorchCodec fallback
                data = audio.get_all_samples().data
                sr_tc = getattr(audio, "sampling_rate", self.target_sr)
                if data.ndim == 2:
                    data = data.mean(dim=0)
                wave = data.to(torch.float32)
                wave = _resample_if_needed(wave, sr_tc, self.target_sr)
                wav = _to_float32_np(wave)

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