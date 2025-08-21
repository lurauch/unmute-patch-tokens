from torch.utils.data import Dataset
from data.base import BaseData, BaseTransforms
from data.utils import extract_waveform
import torch
import numpy as np
import io
import os
import soundfile as sf
from datasets import ClassLabel  # NEW

# ----------------- helpers -----------------

def _resample_linear(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return x.astype(np.float32, copy=False)
    n_out = int(round(len(x) * sr_out / sr_in))
    xi = np.linspace(0, len(x), n_out, endpoint=False)
    return np.interp(xi, np.arange(len(x)), x).astype(np.float32)

def _read_window_from_any(audio_field, frames: int, random_crop: bool):
    """
    Read audio from:
      - dict {'array', 'sampling_rate'}   (already decoded),
      - HF byte-backed object (._hf_encoded['bytes'] or {'bytes': ...}),
      - dict {'path': str} or plain str path.
    Returns (wav: np.float32[time], sr:int).
    """
    # Already-decoded dict
    if isinstance(audio_field, dict) and "array" in audio_field:
        arr = audio_field["array"]
        if isinstance(arr, torch.Tensor):
            arr = arr.detach().cpu().numpy()
        sr = int(audio_field.get("sampling_rate", 16000))
        wav = arr.astype(np.float32, copy=False)
        if random_crop and len(wav) > frames:
            start = np.random.randint(0, len(wav) - frames)
            wav = wav[start:start + frames]
        return wav, sr

    # Byte-backed HF feature
    if hasattr(audio_field, "_hf_encoded"):
        b = audio_field._hf_encoded.get("bytes")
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
    if isinstance(audio_field, dict) and "bytes" in audio_field:
        with sf.SoundFile(io.BytesIO(audio_field["bytes"])) as f:
            sr = f.samplerate
            n = len(f)
            if random_crop and n > frames:
                start = np.random.randint(0, n - frames)
                f.seek(start)
                wav = f.read(frames, dtype="float32", always_2d=False)
            else:
                wav = f.read(dtype="float32", always_2d=False)
        return wav, sr

    # Path-backed
    if isinstance(audio_field, dict) and "path" in audio_field:
        path = audio_field["path"]
    elif isinstance(audio_field, str):
        path = audio_field
    else:
        # very last resort: your existing util
        wav = extract_waveform(audio_field)
        return wav.astype(np.float32, copy=False), 16000

    # soundfile from disk
    with sf.SoundFile(path) as f:
        sr = f.samplerate
        n = len(f)
        if random_crop and n > frames:
            start = np.random.randint(0, n - frames)
            f.seek(start)
            wav = f.read(frames, dtype="float32", always_2d=False)
        else:
            wav = f.read(dtype="float32", always_2d=False)
    return wav, sr


# ----------------- KS2 wrapper -----------------

class KS2(BaseData):
    """KS2 dataset for audio classification (Speech Commands v2-style)."""

    def __init__(
        self,
        dataset,
        transforms: BaseTransforms = None,
        val_split: float = 0.0,
        seed: int = None,
        fallback_ffmpeg: bool = False,
        target_sr: int = 16000,
        duration_s: float = 1.0,
        remove_silence: bool = True,   # NEW: SPC-2 default
        num_proc: int = None,          # NEW: parallel HF map/filter
    ) -> None:
        # make a shallow copy so we can replace splits
        self.dataset = dict(dataset)
        self.fallback_ffmpeg = fallback_ffmpeg
        self.transforms = transforms if transforms is not None else None
        self.train_transform = self.transforms.train_transform if self.transforms else None
        self.eval_transform = self.transforms.eval_transform if self.transforms else None
        self.target_sr = int(target_sr)
        self.duration_s = float(duration_s)
        self._remove_silence = bool(remove_silence)
        self._num_proc = num_proc or max(1, (os.cpu_count() or 1) // 2)

        # Drop _silence_ and densify labels to 0..34 (SPC-2) BEFORE feature extraction
        if self._remove_silence:
            self._drop_silence_and_densify()

        # IMPORTANT: pass the (possibly modified) dataset to BaseData
        super().__init__(self.dataset, val_split, seed)

    def _drop_silence_and_densify(self):
        # Use label schema from the train split
        label_feat = self.dataset["train"].features["label"]
        if not hasattr(label_feat, "names"):
            return
        names = list(label_feat.names)
        if "_silence_" not in names:
            return

        sil_id = names.index("_silence_")
        kept_names = [n for n in names if n != "_silence_"]
        new_feat = ClassLabel(names=kept_names)
        name2new = {n: i for i, n in enumerate(kept_names)}

        def not_sil(ex):
            return ex["label"] != sil_id

        def densify(ex):
            old_name = names[ex["label"]]
            return {"label": name2new[old_name]}

        for split in list(self.dataset.keys()):
            d = self.dataset[split]
            d = d.filter(not_sil, num_proc=self._num_proc, desc=f"drop _silence_ ({split})")
            d = d.map(densify, num_proc=self._num_proc, desc=f"densify labels ({split})")
            d = d.cast_column("label", new_feat)
            self.dataset[split] = d

    @property
    def num_classes(self): # should be 35
        # Prefer ClassLabel if present; otherwise infer
        if "label" in self.dataset["train"].features and hasattr(
            self.dataset["train"].features["label"], "names"
        ):
            return len(self.dataset["train"].features["label"].names)
        return int(max(self.dataset["train"]["label"])) + 1

    def download_datasets(self):
        pass

    @property
    def train_dataset(self):
        return _KS2Dataset(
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
        return _KS2Dataset(
            dataset=self.dataset,
            split="validation",
            transform=self.eval_transform,
            fallback_ffmpeg=self.fallback_ffmpeg,
            target_sr=self.target_sr,
            duration_s=self.duration_s,
        )

    @property
    def train_dataset_eval_transforms(self):
        return _KS2Dataset(
            dataset=self.dataset,
            split="train",
            transform=self.eval_transform,
            fallback_ffmpeg=self.fallback_ffmpeg,
            target_sr=self.target_sr,
            duration_s=self.duration_s,
        )

    @property
    def test_dataset(self):
        return _KS2Dataset(
            dataset=self.dataset,
            split="test",
            transform=self.eval_transform,
            fallback_ffmpeg=self.fallback_ffmpeg,
            target_sr=self.target_sr,
            duration_s=self.duration_s,
        )


class _KS2Dataset(Dataset):
    """Internal KS2 dataset wrapper with byte- and path-backed support."""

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

        # Try to identify silence-like class for random 1s cropping
        self.silence_id = None
        try:
            names = self.dataset.features["label"].names
            for cand in ["_silence_", "silence", "background_noise", "_background_noise_"]:
                if cand in names:
                    self.silence_id = names.index(cand)
                    break
        except Exception:
            self.silence_id = None

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        example = self.dataset[idx]
        y = example["label"]

        # HF datasets vary: audio may live in "audio" (feature), or there is only "path".
        audio_field = example["audio"] if "audio" in example else example.get("path")

        # workstation path (TorchCodec) — try first if available and not disabled
        if not self.fallback_ffmpeg and hasattr(audio_field, "get_all_samples"):
            try:
                arr = audio_field.get_all_samples().data  # [1, T]
                if isinstance(arr, torch.Tensor):
                    wav = arr.squeeze(0).detach().cpu().numpy().astype(np.float32)
                else:
                    wav = np.asarray(arr, dtype=np.float32)
                sr = self.target_sr
            except Exception:
                random_crop = (self.silence_id is not None and int(y) == self.silence_id)
                wav, sr = _read_window_from_any(audio_field, self.window, random_crop)
        else:
            random_crop = (self.silence_id is not None and int(y) == self.silence_id)
            wav, sr = _read_window_from_any(audio_field, self.window, random_crop)

        # resample/PAD/CROP to exact 1s @ target_sr
        if sr != self.target_sr:
            wav = _resample_linear(wav, sr, self.target_sr)
        if len(wav) > self.window:
            wav = wav[:self.window]
        elif len(wav) < self.window:
            wav = np.pad(wav, (0, self.window - len(wav)), mode="constant")

        x = torch.from_numpy(wav).float().unsqueeze(0)  # [1, T]

        if isinstance(y, torch.Tensor) and y.dim() > 1:
            y = y.squeeze()

        if self.transform is not None:
            x = self.transform(x)

        return x, y