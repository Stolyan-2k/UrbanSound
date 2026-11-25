import json
from pathlib import Path

import click
from hydra import compose, initialize_config_module
from omegaconf import OmegaConf


def configuration(overrides):
    with initialize_config_module(
        config_module="urban_sound.configs", version_base="1.3"
    ):
        return OmegaConf.to_container(
            compose(config_name="config", overrides=list(overrides)), resolve=True
        )


@click.group()
def main():
    """Train and run the UrbanSound8K classifier."""


@main.command()
@click.argument("overrides", nargs=-1)
def prepare(overrides):
    """Download and version UrbanSound8K."""
    from urban_sound.data import download_data

    config = configuration(overrides)["data"]
    click.echo(download_data(Path(config["root"]), config["remote"]))


@main.command()
@click.option("--cross-validate", is_flag=True)
@click.argument("overrides", nargs=-1)
def train(cross_validate, overrides):
    """Train and evaluate on the predefined dataset folds."""
    from urban_sound.training import run_training

    run_training(configuration(overrides), cross_validate)


@main.command()
@click.argument("checkpoint", type=click.Path(exists=True, path_type=Path))
@click.argument("overrides", nargs=-1)
def export(checkpoint, overrides):
    """Validate an ONNX export and register the deployment bundle in DVC."""
    from urban_sound.production import export_bundle

    config = configuration(overrides)
    click.echo(export_bundle(checkpoint, config))


@main.command()
@click.argument("wav", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--bundle", type=click.Path(path_type=Path), default="artifacts/model")
@click.option("--remote", default="local")
def infer(wav, bundle, remote):
    """Return ten class probabilities for a WAV file."""
    from urban_sound.inference import predict

    click.echo(json.dumps(predict(wav, bundle, remote), ensure_ascii=False))


@main.command("tensorrt")
@click.argument("bundle", type=click.Path(exists=True, path_type=Path))
@click.option("--trtexec", default="trtexec")
def tensorrt(bundle, trtexec):
    """Build a TensorRT engine using the installed trtexec executable."""
    import subprocess

    engine = bundle.with_suffix(".engine")
    model = bundle / "model.onnx"
    subprocess.run(
        [trtexec, f"--onnx={model}", f"--saveEngine={engine}", "--skipInference"],
        check=True,
    )
    click.echo(engine)


@main.command("log-serving")
@click.argument("bundle", type=click.Path(exists=True, path_type=Path))
@click.argument("overrides", nargs=-1)
def log_serving(bundle, overrides):
    """Publish the deployment bundle to the configured MLflow tracking server."""
    from urban_sound.production import log_serving_model

    click.echo(log_serving_model(bundle, configuration(overrides)))


if __name__ == "__main__":
    main()
