from __future__ import annotations

import json
import logging
from pathlib import Path

import hydra
import mlflow
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from src.data.collate import make_forecast_loader
from src.data.dataset import build_datasets, log_text_coverage
from src.evaluation.metrics import (
    compute_metrics,
    compute_naive_historical_corridor_metrics,
)
from src.models.fusion import loggable_fusion
from src.utils.device import log_cuda_memory, log_torch_device, resolve_device
from src.utils.mlflow_helpers import log_cfg_params
from src.utils.seed import set_seed

log = logging.getLogger(__name__)


def _resolve_device(device_cfg: str) -> torch.device:
    return resolve_device(device_cfg)


def build_model(cfg: DictConfig) -> torch.nn.Module:
    """Instantiate model from config (Stage 1 models are wired in Sprint 2)."""
    name = str(cfg.model.name)
    raise NotImplementedError(
        f"Model '{name}' is not wired in Sprint 1; Stage 1 models will be registered in Sprint 2."
    )


def _forecast_inputs(
    batch: dict, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    ts = batch.get("ts")
    if isinstance(ts, torch.Tensor):
        ts = ts.to(device)
    else:
        ts = None
    return (
        batch["x"].to(device),
        batch["y"].to(device),
        batch["text"].to(device),
        batch["text_seq"].to(device),
        ts,
    )


def _forecast_forward(
    model: torch.nn.Module,
    x: torch.Tensor,
    text: torch.Tensor,
    text_seq: torch.Tensor,
    ts: torch.Tensor | None,
):
    if ts is None:
        return model(x, text, text_seq=text_seq)
    return model(x, text, text_seq=text_seq, ts=ts)


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    close_idx: int = 0,
    target_mode: str = "level",
    return_tensors: bool = False,
) -> dict[str, float] | tuple[dict[str, float], torch.Tensor, torch.Tensor]:
    model.eval()
    preds: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    y_means: list[torch.Tensor] = []
    y_stds: list[torch.Tensor] = []
    last_closes: list[torch.Tensor] = []
    last_raw_closes: list[torch.Tensor] = []
    raw_target_prices: list[torch.Tensor] = []
    idx = getattr(model, "close_idx", getattr(model, "target_idx", close_idx))
    for batch in loader:
        x, y, text, text_seq, ts = _forecast_inputs(batch, device)
        out = _forecast_forward(model, x, text, text_seq, ts)
        pred = out.pred
        preds.append(pred.cpu())
        targets.append(y.cpu())
        if "y_mean" in batch:
            y_means.append(batch["y_mean"].cpu())
            y_stds.append(batch["y_std"].cpu())
        if "last_raw_close" in batch:
            last_raw_closes.append(batch["last_raw_close"].cpu())
        if "raw_target_price" in batch:
            raw_target_prices.append(batch["raw_target_price"].cpu())
        last_closes.append(x[:, -1, idx].cpu())
    pred_cat = torch.cat(preds)
    tgt_cat = torch.cat(targets)
    lc_cat = torch.cat(last_closes) if last_closes else None
    y_mean_cat = torch.cat(y_means) if y_means else None
    y_std_cat = torch.cat(y_stds) if y_stds else None
    last_raw_close_cat = torch.cat(last_raw_closes) if last_raw_closes else None
    raw_target_price_cat = torch.cat(raw_target_prices) if raw_target_prices else None

    if target_mode == "level":
        ds = getattr(loader, "dataset", None)
        if ds is not None and getattr(ds, "target_mode", "level") == "delta":
            target_mode = "delta"

    metrics = compute_metrics(
        pred=pred_cat,
        target=tgt_cat,
        y_mean=y_mean_cat,
        y_std=y_std_cat,
        last_close=lc_cat,
        target_mode=target_mode,
        last_raw_close=last_raw_close_cat,
        raw_target_price=raw_target_price_cat,
    )
    if return_tensors:
        return metrics, pred_cat, tgt_cat
    return metrics


def run_training(cfg: DictConfig) -> dict[str, float]:
    set_seed(int(cfg.train.seed))
    device = _resolve_device(str(cfg.train.device))
    log_torch_device(device, role="train")

    train_ds, val_ds, test_ds = build_datasets(cfg, device=device)
    log.info(
        "Dataset sizes — train: %d, val: %d, test: %d",
        len(train_ds),
        len(val_ds),
        len(test_ds),
    )
    coverage = log_text_coverage(
        {"train": train_ds, "val": val_ds, "test": test_ds},
        train_ds.series,
    )
    if min(len(train_ds), len(val_ds), len(test_ds)) == 0:
        raise RuntimeError(
            "Empty train/val/test split after capping; check tickers, dates, and max_*_windows"
        )

    pin_memory = device.type == "cuda"
    loader_kw = {
        "batch_size": int(cfg.train.batch_size),
        "num_workers": int(cfg.train.num_workers),
        "pin_memory": pin_memory,
    }
    train_loader = make_forecast_loader(train_ds, shuffle=True, **loader_kw)
    val_loader = make_forecast_loader(val_ds, shuffle=False, **loader_kw)
    test_loader = make_forecast_loader(test_ds, shuffle=False, **loader_kw)
    log.info(
        "DataLoader num_workers=%d pin_memory=%s persistent_workers=%s",
        train_loader.num_workers,
        train_loader.pin_memory,
        bool(getattr(train_loader, "persistent_workers", False)),
    )

    model = build_model(cfg).to(device)
    param_device = next(model.parameters()).device
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info("Model parameters on %s n_params=%d", param_device, n_params)
    n_backbone_g12: int | None = None
    if hasattr(model, "backbone") and hasattr(model, "g12"):
        n_bb = sum(p.numel() for p in model.backbone.parameters())
        n_g = sum(p.numel() for p in model.g12.parameters())
        n_backbone_g12 = n_bb + n_g
        log.info("n_params_backbone_g12=%d (backbone=%d g12=%d)", n_backbone_g12, n_bb, n_g)
    if device.type == "cuda" and param_device.type != "cuda":
        raise RuntimeError(f"Model parameters on {param_device}, expected {device}")
    log_cuda_memory("after model.to")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.train.lr),
        weight_decay=float(cfg.train.weight_decay),
    )

    ckpt_dir = Path(cfg.paths.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    model_train_cfg = (
        cfg.model.get("train", {})
        if "model" in cfg and isinstance(cfg.model.get("train"), (dict, DictConfig))
        else {}
    )
    val_metric_name = str(cfg.train.get("val_metric", "mse")).lower()
    if val_metric_name == "mse" and "val_metric" in model_train_cfg:
        val_metric_name = str(model_train_cfg["val_metric"]).lower()

    patience = int(cfg.train.get("patience", 5))
    if patience == 5 and "patience" in model_train_cfg:
        patience = int(model_train_cfg["patience"])

    is_maximize = val_metric_name in ("macro_f1", "f1", "da", "accuracy")
    best_val = float("-inf") if is_maximize else float("inf")
    patience_left = int(patience)

    loss_cfg = cfg.model.get("loss", {})
    lambda_c = float(loss_cfg.get("lambda_c", 0.0))
    lambda_e = float(loss_cfg.get("lambda_e", 0.0))
    lambda_d = float(loss_cfg.get("lambda_d", 0.0))
    loss_kind = str(loss_cfg.get("kind", "mse"))
    huber_delta = float(loss_cfg.get("delta", 1.0))
    gamma_dir = float(loss_cfg.get("gamma_dir", 0.1))
    alpha_corr = float(loss_cfg.get("alpha_corr", 0.3))
    beta_scale = float(loss_cfg.get("beta_scale", 0.0))
    lambda_cross = float(loss_cfg.get("lambda_cross", 1.0))
    target_mode = str(
        cfg.model.get("target_mode")
        if "model" in cfg and cfg.model.get("target_mode") is not None
        else cfg.data.get("target_mode", "level")
    )

    mlflow_enabled = bool(cfg.train.mlflow.enabled)
    if mlflow_enabled:
        mlflow.set_tracking_uri(str(cfg.train.mlflow.tracking_uri))
        mlflow.set_experiment(str(cfg.train.mlflow.experiment_name))

    with mlflow.start_run(run_name=str(cfg.experiment.name), nested=False) if mlflow_enabled else _nullcontext():
        if mlflow_enabled:
            log_cfg_params(cfg)
            mlflow.log_param("device", str(device))
            mlflow.log_param("n_params", n_params)
            mlflow.log_param("target_mode", target_mode)
            mlflow.log_param("beta_scale", beta_scale)
            mlflow.log_param("lambda_cross", lambda_cross)
            mlflow.log_param("val_metric", val_metric_name)
            if val_metric_name in ("winkler_da_pareto", "pareto"):
                mlflow.log_param("da_threshold", float(cfg.train.get("da_threshold", model_train_cfg.get("da_threshold", 0.53))))
            mlflow.log_param("patience", patience)
            if n_backbone_g12 is not None:
                mlflow.log_param("n_params_backbone_g12", n_backbone_g12)
            fusion_cfg = cfg.model.get("fusion")
            if fusion_cfg is not None:
                for key, value in loggable_fusion(fusion_cfg).items():
                    mlflow.log_param(f"fusion.{key}", value)
            if coverage:
                mlflow.log_metrics({k: float(v) for k, v in coverage.items()})

        for epoch in range(1, int(cfg.train.epochs) + 1):
            model.train()
            epoch_loss = 0.0
            sum_l_pred = 0.0
            sum_l_c = 0.0
            sum_l_e = 0.0
            sum_l_d = 0.0
            sum_l_scale = 0.0
            sum_l_cross = 0.0
            sum_l_pinball = 0.0
            n_batches = 0
            for batch in train_loader:
                x, y, text, text_seq, ts = _forecast_inputs(batch, device)
                if n_batches == 0:
                    log.info(
                        "First batch text L2 mean=%.4f (0 means empty/zero embeddings)",
                        float(text.norm(dim=-1).mean()),
                    )
                    log.info(
                        "First batch shapes x=%s text=%s text_seq=%s ts=%s",
                        tuple(x.shape),
                        tuple(text.shape),
                        tuple(text_seq.shape),
                        None if ts is None else tuple(ts.shape),
                    )
                    log_cuda_memory("first train batch")
                optimizer.zero_grad(set_to_none=True)
                out = _forecast_forward(model, x, text, text_seq, ts)
                if not hasattr(model, "compute_loss"):
                    raise NotImplementedError(f"{type(model).__name__} has no compute_loss")
                loss, train_metrics = model.compute_loss(
                    out,
                    y,
                    lambda_c=lambda_c,
                    lambda_e=lambda_e,
                    lambda_d=lambda_d,
                    loss_kind=loss_kind,
                    huber_delta=huber_delta,
                    gamma_dir=gamma_dir,
                    alpha_corr=alpha_corr,
                    beta_scale=beta_scale,
                    lambda_cross=lambda_cross,
                )
                loss.backward()
                if cfg.train.grad_clip:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.train.grad_clip))
                optimizer.step()
                epoch_loss += train_metrics["loss"]
                sum_l_pred += train_metrics["l_pred"]
                sum_l_c += train_metrics["l_c"]
                sum_l_e += train_metrics["l_e"]
                sum_l_d += train_metrics["l_d"]
                sum_l_scale += train_metrics.get("l_scale", 0.0)
                sum_l_cross += train_metrics.get("l_cross", 0.0)
                sum_l_pinball += train_metrics.get("l_pinball", 0.0)
                n_batches += 1

            if epoch % int(cfg.train.eval_every) == 0:
                val_metrics = evaluate(model, val_loader, device, target_mode=target_mode)
                avg_loss = epoch_loss / max(n_batches, 1)
                avg_lp = sum_l_pred / max(n_batches, 1)
                avg_lc = sum_l_c / max(n_batches, 1)
                avg_le = sum_l_e / max(n_batches, 1)
                avg_ld = sum_l_d / max(n_batches, 1)
                avg_lscale = sum_l_scale / max(n_batches, 1)
                avg_lcross = sum_l_cross / max(n_batches, 1)
                avg_lpinball = sum_l_pinball / max(n_batches, 1)
                da_val_str = f" val_da={val_metrics['da']:.4f}" if "da" in val_metrics else ""
                q_val_str = ""
                if "quantile_coverage" in val_metrics:
                    q_val_str = f" cov80={val_metrics['quantile_coverage']:.4f} sharp={val_metrics['quantile_sharpness']:.4f} winkler={val_metrics['quantile_winkler']:.4f}"
                    if "pinball" in val_metrics:
                        q_val_str += f" pinball={val_metrics['pinball']:.4f}"
                log.info(
                    "Epoch %d — train_loss=%.4f l_pred=%.4f l_scale=%.4f l_cross=%.4f l_c=%.4f l_e=%.4f l_d=%.4f "
                    "val_mse=%.4f val_mae=%.4f%s%s",
                    epoch,
                    avg_loss,
                    avg_lp,
                    avg_lscale,
                    avg_lcross,
                    avg_lc,
                    avg_le,
                    avg_ld,
                    val_metrics["mse"],
                    val_metrics["mae"],
                    da_val_str,
                    q_val_str,
                )
                if mlflow_enabled:
                    row = {
                        "train_loss": avg_loss,
                        "train_l_pred": avg_lp,
                        "train_l_scale": avg_lscale,
                        "train_l_c": avg_lc,
                        "train_l_e": avg_le,
                        "train_l_d": avg_ld,
                        "val_mse": val_metrics["mse"],
                        "val_mae": val_metrics["mae"],
                    }
                    if "l_cross" in train_metrics:
                        row["train_l_cross"] = avg_lcross
                    if "l_pinball" in train_metrics:
                        row["train_l_pinball"] = avg_lpinball
                    if "da" in val_metrics:
                        row["val_da"] = val_metrics["da"]
                    if "mae_denorm" in val_metrics:
                        row["val_mae_denorm"] = val_metrics["mae_denorm"]
                    if val_metric_name in ("winkler_da_pareto", "pareto"):
                        val_winkler = float(val_metrics.get("winkler", val_metrics.get("quantile_winkler", val_metrics["mse"])))
                        val_da = float(val_metrics.get("da", val_metrics.get("delta_da", val_metrics.get("test_da", 0.5))))
                        da_thresh = float(cfg.train.get("da_threshold", model_train_cfg.get("da_threshold", 0.53)))
                        row["val_winkler_da_pareto"] = val_winkler + (da_thresh - val_da) * 1.0 if val_da < da_thresh else val_winkler
                    for k in (
                        "delta_mse", "delta_mae", "delta_da", "test_mse_price", "test_da", "test_mae_denorm",
                        "quantile_coverage", "quantile_sharpness", "quantile_winkler", "pinball", "quantile_pinball"
                    ):
                        if k in val_metrics:
                            row[f"val_{k}"] = val_metrics[k]
                    mlflow.log_metrics(row, step=epoch)
                if val_metric_name in ("winkler", "quantile_winkler"):
                    current_val = float(val_metrics.get("winkler", val_metrics.get("quantile_winkler", val_metrics["mse"])))
                elif val_metric_name in ("winkler_da_pareto", "pareto"):
                    val_winkler = float(val_metrics.get("winkler", val_metrics.get("quantile_winkler", val_metrics["mse"])))
                    val_da = float(val_metrics.get("da", val_metrics.get("delta_da", val_metrics.get("test_da", 0.5))))
                    da_threshold = float(cfg.train.get("da_threshold", model_train_cfg.get("da_threshold", 0.53)))
                    if val_da < da_threshold:
                        current_val = val_winkler + (da_threshold - val_da) * 1.0
                    else:
                        current_val = val_winkler
                elif val_metric_name in ("pinball", "val_loss"):
                    current_val = float(val_metrics.get("pinball", val_metrics.get("val_loss", avg_loss)))
                elif val_metric_name in ("macro_f1", "f1"):
                    current_val = float(val_metrics.get("macro_f1", 0.0))
                else:  # "mse"
                    current_val = float(val_metrics["mse"])

                is_better = (current_val > best_val) if is_maximize else (current_val < best_val)
                if is_better:
                    best_val = current_val
                    patience_left = int(patience)
                    torch.save(model.state_dict(), ckpt_dir / "best.pt")
                    log.info("Best checkpoint updated by %s: %.6f at epoch %d", val_metric_name, current_val, epoch)
                else:
                    patience_left -= 1
                    if patience_left <= 0:
                        log.info("Early stopping at epoch %d", epoch)
                        break

        best_path = ckpt_dir / "best.pt"
        if best_path.exists():
            model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))

        test_metrics, test_preds, test_targets = evaluate(
            model, test_loader, device, target_mode=target_mode, return_tensors=True
        )
        torch.save(
            {"preds": test_preds, "targets": test_targets},
            Path(cfg.paths.output_dir) / "test_predictions.pt",
        )
        if test_preds.dim() == 3 and test_preds.shape[-1] == 3:
            from src.evaluation.conformal import apply_adaptive_conformal_inference

            aci_res = apply_adaptive_conformal_inference(
                test_preds, test_targets, alpha=0.20, gamma=0.005
            )
            log.info(
                "Test ACI Conformal (gamma=0.005) — cov80=%.4f sharp=%.4f winkler=%.4f",
                aci_res["coverage"],
                aci_res["sharpness"],
                aci_res["winkler"],
            )
            test_metrics["aci_coverage"] = aci_res["coverage"]
            test_metrics["aci_sharpness"] = aci_res["sharpness"]
            test_metrics["aci_winkler"] = aci_res["winkler"]
            torch.save(
                aci_res["calibrated_preds"],
                Path(cfg.paths.output_dir) / "calibrated_predictions.pt",
            )

        naive_metrics: dict[str, float] = {}
        if "quantile_coverage" in test_metrics or val_metric_name in ("winkler", "pinball", "winkler_da_pareto", "pareto"):
            naive_metrics = compute_naive_historical_corridor_metrics(test_ds, horizon=int(cfg.data.horizon))
            if "naive_winkler" in naive_metrics:
                log.info(
                    "Naive Historical Corridor (Baseline) — cov80=%.4f sharp=%.4f winkler=%.4f",
                    naive_metrics["naive_coverage"],
                    naive_metrics["naive_sharpness"],
                    naive_metrics["naive_winkler"],
                )

        da_test_str = f" da={test_metrics['da']:.4f}" if "da" in test_metrics else ""
        delta_str = ""
        if "delta_mse" in test_metrics:
            delta_str = f" delta_mse={test_metrics['delta_mse']:.6f} delta_da={test_metrics['delta_da']:.4f} mse_price={test_metrics.get('test_mse_price', 0.0):.4f}"
        q_test_str = ""
        if "quantile_coverage" in test_metrics:
            q_test_str = f" cov80={test_metrics['quantile_coverage']:.4f} sharp={test_metrics['quantile_sharpness']:.4f} winkler={test_metrics['quantile_winkler']:.4f}"
            log.info(
                "Test Distributional — cov80=%.4f sharp=%.4f winkler=%.4f (Naive Baseline: cov80=%.4f sharp=%.4f winkler=%.4f)",
                test_metrics["quantile_coverage"],
                test_metrics["quantile_sharpness"],
                test_metrics["quantile_winkler"],
                naive_metrics.get("naive_coverage", 0.0),
                naive_metrics.get("naive_sharpness", 0.0),
                naive_metrics.get("naive_winkler", 0.0),
            )
            log.info(
                "Test Median Point — mse=%.4f mae=%.4f%s mae_denorm=%s%s",
                test_metrics["mse"],
                test_metrics["mae"],
                da_test_str,
                f"{test_metrics['mae_denorm']:.4f}" if "mae_denorm" in test_metrics else "n/a",
                delta_str,
            )
        else:
            log.info(
                "Test — mse=%.4f mae=%.4f%s mae_denorm=%s%s",
                test_metrics["mse"],
                test_metrics["mae"],
                da_test_str,
                f"{test_metrics['mae_denorm']:.4f}" if "mae_denorm" in test_metrics else "n/a",
                delta_str,
            )
        log.info(
            "METRICS_ROW model=%s horizon=%s mse=%.4f mae=%.4f%s mae_denorm=%s%s%s",
            cfg.model.name,
            cfg.data.horizon,
            test_metrics["mse"],
            test_metrics["mae"],
            da_test_str,
            f"{test_metrics['mae_denorm']:.4f}" if "mae_denorm" in test_metrics else "n/a",
            delta_str,
            q_test_str,
        )
        log.info(
            "H1_ROW model=%s horizon=%s mse=%.4f mae=%.4f%s",
            cfg.model.name,
            cfg.data.horizon,
            test_metrics["mse"],
            test_metrics["mae"],
            da_test_str,
        )
        metrics_path = Path(cfg.paths.output_dir) / "metrics.json"
        metrics_dict = {
            "model": str(cfg.model.name),
            "horizon": int(cfg.data.horizon),
            "seed": int(cfg.train.seed),
            "val_metric": val_metric_name,
            "normalize": str(cfg.data.get("normalize")),
            "target_mode": target_mode,
            "mse": test_metrics["mse"],
            "mae": test_metrics["mae"],
            "mae_denorm": test_metrics.get("mae_denorm"),
        }
        if "da" in test_metrics:
            metrics_dict["da"] = test_metrics["da"]
        for k in (
            "delta_mse", "delta_mae", "delta_da", "test_mse_price", "test_da", "test_mae_denorm",
            "quantile_coverage", "quantile_sharpness", "quantile_winkler",
            "aci_coverage", "aci_sharpness", "aci_winkler",
        ):
            if k in test_metrics:
                metrics_dict[k] = test_metrics[k]
        for k in ("naive_coverage", "naive_sharpness", "naive_winkler"):
            if k in naive_metrics:
                metrics_dict[k] = naive_metrics[k]
        metrics_path.write_text(
            json.dumps(metrics_dict, indent=2),
            encoding="utf-8",
        )
        if mlflow_enabled:
            test_log = {"test_mse": test_metrics["mse"], "test_mae": test_metrics["mae"]}
            if "da" in test_metrics:
                test_log["test_da"] = test_metrics["da"]
            if "mae_denorm" in test_metrics:
                test_log["test_mae_denorm"] = test_metrics["mae_denorm"]
            for k in (
                "delta_mse", "delta_mae", "delta_da", "test_mse_price", "test_da", "test_mae_denorm",
                "quantile_coverage", "quantile_sharpness", "quantile_winkler",
                "aci_coverage", "aci_sharpness", "aci_winkler",
            ):
                if k in test_metrics:
                    test_log[k] = test_metrics[k]
            for k in ("naive_coverage", "naive_sharpness", "naive_winkler"):
                if k in naive_metrics:
                    test_log[f"test_{k}"] = naive_metrics[k]
            mlflow.log_metrics(test_log)
            mlflow.log_artifact(str(metrics_path))

        OmegaConf.save(cfg, Path(cfg.paths.output_dir) / "config_resolved.yaml")
        return test_metrics


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, *args):
        return False


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    )
    log.info("Resolved experiment: %s", cfg.experiment.name)
    run_training(cfg)


if __name__ == "__main__":
    main()
