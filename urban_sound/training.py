import json
import subprocess
from pathlib import Path

import lightning.pytorch as pl
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger, MLFlowLogger
from torch.nn import functional as functional
from torch.utils.data import DataLoader, Dataset
from torchmetrics.classification import MulticlassConfusionMatrix

from urban_sound.audio import CLASSES, logmel, normalize
from urban_sound.data import FOLDS, download_data, load_rows
from urban_sound.network import make_network


class Clips(Dataset):
    def __init__(self, rows, metadata, augment):
        self.rows = rows
        self.metadata = metadata
        self.augment = augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        path, label = self.rows[index]
        rng = (
            np.random.default_rng(np.random.randint(2**32, dtype=np.uint32))
            if self.augment
            else None
        )
        audio = self.metadata["audio"]
        features = logmel(path, audio, rng, crop=True)
        result = normalize(
            features, self.metadata["mean"], self.metadata["std"], audio, rng
        )
        return result, label


def describe(rows, audio):
    total = square = 0.0
    count = 0
    for path, _ in rows:
        features = logmel(path, audio, crop=True).astype(np.float64)
        total += features.sum()
        square += np.square(features).sum()
        count += features.size
    mean = float(total / count)
    std = max(float(max(square / count - mean**2, 0) ** 0.5), 1e-6)
    return dict(mean=mean, std=std, audio=audio, classes=list(CLASSES))


class Classifier(pl.LightningModule):
    def __init__(self, model_config, metadata):
        super().__init__()
        self.save_hyperparameters()
        self.network = make_network(model_config["name"], model_config["pretrained"])
        self.matrix = MulticlassConfusionMatrix(num_classes=len(CLASSES))

    def on_train_epoch_start(self):
        model = self.hparams.model_config
        if model["name"] == "resnet18":
            backbone = self.network.backbone
            warmup = self.current_epoch < model["warmup_epochs"]
            backbone.requires_grad_(not warmup)
            backbone.train(not warmup)
            backbone.fc.requires_grad_(True)
            backbone.fc.train()

    def configure_optimizers(self):
        config = self.hparams.model_config
        rate = config["learning_rate"]
        optimizer = torch.optim.Adam(self.parameters(), lr=rate)
        schedule = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda epoch: 10 if epoch < config["warmup_epochs"] else 1
        )
        return [optimizer], [schedule]

    def training_step(self, batch, batch_idx):
        features, labels = batch
        loss = functional.cross_entropy(self.network(features), labels)
        self.log("train_loss", loss, on_epoch=True, on_step=False)
        return loss

    def evaluate(self, batch, stage):
        features, labels = batch
        logits = self.network(features)
        self.log(f"{stage}_loss", functional.cross_entropy(logits, labels))
        self.matrix.update(logits.argmax(dim=1), labels)

    def validation_step(self, batch, batch_idx):
        self.evaluate(batch, "val")

    def test_step(self, batch, batch_idx):
        self.evaluate(batch, "test")

    def report(self, stage):
        counts = self.matrix.compute().float()
        scores = 2 * counts.diag() / (counts.sum(0) + counts.sum(1)).clamp_min(1)
        self.log(f"{stage}_macro_f1", scores.mean())
        self.log(f"{stage}_accuracy", counts.diag().sum() / counts.sum())
        if stage == "test":
            self.test_matrix = counts.int().cpu().tolist()
            for name, score in zip(CLASSES, scores):
                self.log(f"test_f1_{name}", score)
        self.matrix.reset()

    def on_validation_epoch_end(self):
        self.report("val")

    def on_test_epoch_end(self):
        self.report("test")


def run_fold(config, root, training, validation, test, checkpoint=None):
    import pandas as pd

    params = config["train"]
    pl.seed_everything(params["seed"], workers=True)
    settings = config["tracking"]
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    name = config["model"]["name"]
    logger = MLFlowLogger(
        experiment_name=settings["experiment"],
        tracking_uri=settings["uri"],
        run_name=f"{name}-test{test}",
        tags={"git_commit": commit},
    )
    csv = CSVLogger(settings["plots"], name=name, version=logger.run_id)
    folder = Path(csv.log_dir)
    folder.mkdir(parents=True, exist_ok=True)
    logger.log_hyperparams(
        dict(
            config=config,
            train_folds=training,
            validation=validation,
            test=test,
            data_version=root.with_suffix(".dvc").read_text("utf-8"),
        )
    )
    rows = load_rows(root, training, params["limit_per_fold"])
    metadata = describe(rows, config["audio"])

    def loader(records, augment=False):
        return DataLoader(
            Clips(records, metadata, augment),
            batch_size=params["batch_size"],
            shuffle=augment,
            num_workers=params["workers"],
        )

    callback = ModelCheckpoint(
        dirpath=Path("artifacts") / logger.run_id,
        filename="model",
        monitor="val_macro_f1" if validation else None,
        mode="max",
    )
    trainer = pl.Trainer(
        max_epochs=params["epochs"],
        accelerator=params["accelerator"],
        devices=1,
        logger=[logger, csv],
        callbacks=[callback],
        deterministic=True,
        num_sanity_val_steps=0,
        log_every_n_steps=1,
    )
    model = Classifier(config["model"], metadata)
    val = (
        loader(load_rows(root, [validation], params["limit_per_fold"]))
        if validation
        else None
    )
    trainer.fit(model, loader(rows, True), val, ckpt_path=checkpoint)
    result = trainer.test(
        model,
        dataloaders=loader(load_rows(root, [test], params["limit_per_fold"])),
        ckpt_path=callback.best_model_path,
    )[0]
    (folder / "confusion_matrix.json").write_text(json.dumps(model.test_matrix))
    history = pd.read_csv(folder / "metrics.csv")
    for column in ("train_loss", "val_loss", "val_macro_f1", "val_accuracy"):
        if column in history:
            points = history[["epoch", column]].dropna()
            fig, axis = plt.subplots()
            axis.plot(points["epoch"], points[column], marker="o")
            axis.set(xlabel="Epoch", ylabel=column)
            fig.savefig(folder / f"{column}.png", bbox_inches="tight")
            plt.close(fig)
    logger.experiment.log_artifacts(logger.run_id, str(folder), "plots")
    print(f"Checkpoint: {callback.best_model_path}")
    return result


def run_training(config, cross_validate):
    root = Path(config["data"]["root"])
    download_data(root, config["data"]["remote"])
    params = config["train"]
    if not cross_validate:
        folds = [*params["train_folds"], params["val_fold"], params["test_fold"]]
        if len(set(folds)) != len(folds) or not set(folds).issubset(FOLDS):
            raise ValueError("Use distinct folds numbered 1 through 10")
        return run_fold(
            config, root, params["train_folds"], params["val_fold"], params["test_fold"]
        )
    results = [
        run_fold(config, root, [fold for fold in FOLDS if fold != test], None, test)
        for test in FOLDS
    ]
    mlflow.set_tracking_uri(config["tracking"]["uri"])
    mlflow.set_experiment(config["tracking"]["experiment"])
    with mlflow.start_run(run_name=f"cv-{config['model']['name']}"):
        for key in results[0]:
            values = [row[key] for row in results]
            mlflow.log_metrics(
                {f"{key}_mean": np.mean(values), f"{key}_std": np.std(values, ddof=1)}
            )
        mlflow.log_dict(dict(config=config, folds=results), "cross_validation.json")
