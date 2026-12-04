import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
import numpy as np
import onnxruntime as ort
import torch

from urban_sound.data import dvc
from urban_sound.inference import Predictor
from urban_sound.network import Probabilities, make_network


def export_bundle(checkpoint, config):
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    params = state["hyper_parameters"]
    metadata = params["metadata"]
    model = make_network(params["model_config"]["name"])
    weights = {
        key.removeprefix("network."): value
        for key, value in state["state_dict"].items()
        if key.startswith("network.")
    }
    model.load_state_dict(weights)
    model = Probabilities(model).eval()
    audio = metadata["audio"]
    length = audio["seconds"] * audio["sample_rate"]
    frames = (
        1 + (length + 2 * (audio["n_fft"] // 2) - audio["n_fft"]) // audio["hop_length"]
    )
    sample = torch.randn(1, 1, audio["n_mels"], frames)
    bundle = Path(config["production"]["artifact"])
    bundle.parent.mkdir(parents=True, exist_ok=True)
    if bundle.exists():
        raise FileExistsError(f"Choose an unused production.artifact path: {bundle}")
    with TemporaryDirectory(dir=bundle.parent) as folder:
        stage = Path(folder) / "bundle"
        stage.mkdir()
        target = stage / "model.onnx"
        torch.onnx.export(
            model,
            sample,
            str(target),
            input_names=["features"],
            output_names=["probabilities"],
            opset_version=config["production"]["opset"],
        )
        session = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"])
        actual = session.run(None, {"features": sample.numpy()})[0]
        del session
        np.testing.assert_allclose(
            actual, model(sample).detach().numpy(), rtol=1e-4, atol=1e-5
        )
        (stage / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
        bundle.mkdir()
        try:
            for file in stage.iterdir():
                shutil.copyfile(file, bundle / file.name)
        except OSError:
            shutil.rmtree(bundle)
            raise
    dvc("add", bundle)
    dvc("push", "-r", config["data"]["remote"], bundle.with_suffix(".dvc"))
    return bundle


class ServingModel(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        self.predictor = Predictor(Path(context.artifacts["bundle"]))

    def predict(self, context, model_input, params=None):
        return [
            self.predictor.predict_base64(value) for value in model_input["wav_base64"]
        ]


def log_serving_model(bundle, config):
    mlflow.set_tracking_uri(config["tracking"]["uri"])
    mlflow.set_experiment(config["tracking"]["experiment"])
    with mlflow.start_run():
        result = mlflow.pyfunc.log_model(
            name=config["production"]["model_name"],
            python_model=ServingModel(),
            artifacts={"bundle": str(bundle)},
            code_paths=[str(Path(__file__).parent)],
        )
    return result.model_uri
