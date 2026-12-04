import base64
import binascii
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import onnxruntime as ort

from urban_sound.audio import logmel, normalize
from urban_sound.data import pull


class Predictor:
    def __init__(self, bundle):
        self.metadata = json.loads((bundle / "metadata.json").read_text("utf-8"))
        self.session = ort.InferenceSession(
            str(bundle / "model.onnx"), providers=["CPUExecutionProvider"]
        )

    def predict(self, wav):
        metadata = self.metadata
        config = metadata["audio"]
        features = normalize(
            logmel(wav, config), metadata["mean"], metadata["std"], config
        )
        probabilities = self.session.run(
            ["probabilities"], {"features": features[None]}
        )
        scores = probabilities[0][0]
        label = int(scores.argmax())
        return {
            "class_id": label,
            "class_name": metadata["classes"][label],
            "probabilities": scores.tolist(),
        }

    def predict_base64(self, encoded):
        if len(encoded) > 32_000_000:
            raise ValueError("Encoded WAV exceeds the request size limit")
        try:
            contents = base64.b64decode(encoded, validate=True)
        except (ValueError, binascii.Error) as error:
            raise ValueError("Expected base64-encoded WAV") from error
        with TemporaryDirectory() as folder:
            path = Path(folder) / "audio.wav"
            path.write_bytes(contents)
            return self.predict(path)


def predict(wav, bundle, remote):
    pull(bundle, remote)
    return Predictor(bundle).predict(wav)
