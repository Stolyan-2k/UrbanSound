from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

CLASSES = (
    "air_conditioner",
    "car_horn",
    "children_playing",
    "dog_bark",
    "drilling",
    "engine_idling",
    "gun_shot",
    "jackhammer",
    "siren",
    "street_music",
)


def logmel(path, config, rng=None, *, crop=False):
    with sf.SoundFile(Path(path)) as stream:
        if stream.format not in {"WAV", "WAVEX", "RF64"} or not stream.frames:
            raise ValueError(f"Expected a non-empty WAV file: {path}")
        max_frames = stream.samplerate * config["seconds"]
        if stream.frames > max_frames and not crop:
            raise ValueError(f"WAV exceeds {config['seconds']} seconds: {path}")
        sample_rate = stream.samplerate
        audio = stream.read(
            frames=min(stream.frames, max_frames), dtype="float32", always_2d=True
        ).mean(axis=1)
    if not np.isfinite(audio).all():
        raise ValueError(f"WAV contains non-finite samples: {path}")
    target_rate = config["sample_rate"]
    audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=target_rate)
    audio = librosa.util.fix_length(audio, size=target_rate * config["seconds"])
    if rng is not None:
        audio *= 10 ** (rng.uniform(-config["gain_db"], config["gain_db"]) / 20)
        max_shift = round(config["shift_seconds"] * target_rate)
        shift = rng.integers(-max_shift, max_shift + 1)
        audio = np.roll(audio, shift)
        if shift > 0:
            audio[:shift] = 0
        elif shift < 0:
            audio[shift:] = 0

    power = librosa.feature.melspectrogram(
        y=audio,
        sr=target_rate,
        n_fft=config["n_fft"],
        hop_length=config["hop_length"],
        n_mels=config["n_mels"],
    )
    return librosa.power_to_db(power, top_db=config["top_db"])[None, :, :]


def normalize(features, mean, std, config, rng=None):
    features = (features - mean) / std
    if rng is not None:
        for axis, key in [(1, "freq_mask"), (2, "time_mask")]:
            size = features.shape[axis]
            width = rng.integers(0, min(size, config[key]) + 1)
            start = rng.integers(0, size - width + 1)
            region = [slice(None)] * features.ndim
            region[axis] = slice(start, start + width)
            features[tuple(region)] = 0
    return features.astype(np.float32, copy=False)
