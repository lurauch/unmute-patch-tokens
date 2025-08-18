import io, numpy as np, torch
from torch.utils.data import Dataset, get_worker_info
import soundfile as sf  # uses libsndfile (already works on your cluster)

def _resample_linear(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out: 
        return x.astype(np.float32, copy=False)
    n_out = int(round(len(x) * sr_out / sr_in))
    xi = np.linspace(0, len(x), n_out, endpoint=False)
    return np.interp(xi, np.arange(len(x)), x).astype(np.float32)

def _read_window_from_feature(au, window: int, rng: np.random.Generator, do_random: bool):
    """
    Returns (wav: np.float32, sr:int) from a HF audio feature that may be:
      - dict with 'array' (already decoded), or
      - byte-backed (AudioDecoder), exposing ._hf_encoded['bytes'] or {'bytes': ...}.
    Crops 'window' frames randomly if do_random=True; otherwise returns full audio.
    """
    # Case 1: already-decoded array (HF sometimes returns this on older stacks)
    if isinstance(au, dict) and "array" in au:
        wav = au["array"].detach().cpu().numpy() if isinstance(au["array"], torch.Tensor) else au["array"]
        sr = int(au.get("sampling_rate", 16000))
        wav = wav.astype(np.float32, copy=False)
        if do_random and len(wav) > window:
            start = int(rng.integers(0, len(wav) - window))
            wav = wav[start:start + window]
        return wav, sr

    # Case 2: byte-backed object
    if hasattr(au, "_hf_encoded"):
        b = au._hf_encoded.get("bytes")
    elif isinstance(au, dict) and "bytes" in au:
        b = au["bytes"]
    else:
        raise RuntimeError("Unsupported HF audio feature (no bytes/array).")

    with sf.SoundFile(io.BytesIO(b)) as f:
        sr = f.samplerate
        n = len(f)
        if do_random and n > window:
            start = int(rng.integers(0, n - window))
            f.seek(start)
            wav = f.read(window, dtype="float32", always_2d=False)
        else:
            wav = f.read(dtype="float32", always_2d=False)
    return wav, sr


class KS1Dataset(Dataset):
    """
    On-the-fly loader for google/speech_commands that:
      - reads from HF bytes (no path/TorchCodec needed),
      - randomly crops 1 s from long _silence_ files,
      - pads/crops to exact length,
      - optional linear resampling (no torchaudio dependency).
    """
    def __init__(
        self,
        dataset_dict,              # HuggingFace DatasetDict
        split: str = "train",
        duration_s: float = 1.0,
        target_sr: int = 16000,
        transform=None,
        seed: int | None = None,
        randomize_only_silence: bool = True,
    ):
        self.ds = dataset_dict[split]
        self.transform = transform
        self.target_sr = int(target_sr)
        self.window = int(round(duration_s * self.target_sr))
        self.seed = 0 if seed is None else int(seed)
        self.randomize_only_silence = randomize_only_silence
        self.epoch = 0  # can be changed via set_epoch(...) from your Trainer
        # label mapping
        self.label_names = self.ds.features["label"].names
        self.silence_id = self.label_names.index("_silence_")

    def __len__(self):
        return len(self.ds)

    def set_epoch(self, epoch: int):
        """Call this from your loop to change the random crop across epochs."""
        self.epoch = int(epoch)

    def _rng(self, idx: int):
        wi = get_worker_info()
        base = self.seed + (0 if wi is None else wi.seed)
        # vary by item and epoch for deterministic-but-changing crops
        return np.random.default_rng(base + idx + self.epoch * len(self.ds))

    def __getitem__(self, idx: int):
        ex = self.ds[idx]
        y = ex["label"]

        do_random = (ex["label"] == self.silence_id) if self.randomize_only_silence else True
        wav, sr = _read_window_from_feature(ex["audio"], self.window, self._rng(idx), do_random)

        # resample if needed (simple, dependency-free)
        if sr != self.target_sr:
            wav = _resample_linear(wav, sr, self.target_sr)

        # enforce exact length (pad/crop)
        if len(wav) > self.window:
            wav = wav[:self.window]
        elif len(wav) < self.window:
            wav = np.pad(wav, (0, self.window - len(wav)), mode="constant")

        x = torch.from_numpy(wav).float()      # shape [T]; add channel if your transform expects it
        # if you need [1, T] like before:
        # x = x.unsqueeze(0)

        if isinstance(y, torch.Tensor):
            y = y.squeeze()

        if self.transform is not None:
            x = self.transform(x)

        return x, y