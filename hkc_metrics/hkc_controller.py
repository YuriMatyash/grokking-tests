from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from . import k_metrics as K
from . import c_metrics as C
from . import h_metrics as H


class HKCController:

    METRICS = ("K1", "K2", "K3", "K4", "C1", "C2", "C3", "H1", "H2", "H3", "A_shift")
    GROUPS = {
        "K1": "K", "K2": "K", "K3": "K", "K4": "K",
        "C1": "C", "C2": "C", "C3": "C",
        "H1": "H", "H2": "H", "H3": "H",
        "A_shift": "alignment",
    }

    def __init__(self, archive_path: str | Path, device: str = "auto", batch_size: int = 1024):
        self.path = Path(archive_path).expanduser().resolve()
        if not self.path.is_file():
            raise FileNotFoundError(f"HKC archive not found: {self.path}")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.batch_size = int(batch_size)
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        with h5py.File(self.path, "r") as archive:
            if "dataset" not in archive or "snapshots" not in archive:
                raise ValueError("Not an Experiment 2 HKC archive (missing dataset/snapshots)")
            self.config = json.loads(archive.attrs["config_json"])
            self.architecture = json.loads(archive.attrs["architecture_json"])
            self.settings = json.loads(archive.attrs["training_settings_json"])
            self.modulus = int(self.settings["modulus"])
            self.width = int(self.architecture["embedding_dim"])

    def available_epochs(self) -> list[int]:
        with h5py.File(self.path, "r") as archive:
            return sorted(int(key.removeprefix("epoch_")) for key in archive["snapshots"].keys())

    def available_metrics(self) -> tuple[str, ...]:
        return self.METRICS

    def load_snapshot(self, epoch: int) -> dict[str, np.ndarray]:
        """Load exact saved model tensors as CPU NumPy arrays."""
        with h5py.File(self.path, "r") as archive:
            key = f"snapshots/epoch_{int(epoch):05d}"
            if key not in archive:
                raise KeyError(f"Snapshot not found: epoch {epoch}")
            return {name: data[()] for name, data in archive[key].items()}

    def _resolve_epochs(self, epochs) -> list[int]:
        available = self.available_epochs()
        if epochs is None or epochs == "all":
            return available
        if epochs == "first_last":
            return [available[0]] if len(available) == 1 else [available[0], available[-1]]
        if isinstance(epochs, (int, np.integer)):
            epochs = [int(epochs)]
        requested = sorted(set(int(x) for x in epochs))
        missing = sorted(set(requested) - set(available))
        if missing:
            raise ValueError(f"Unavailable snapshot epochs: {missing}; saved: {available[:8]}...")
        return requested

    def _resolve_metrics(self, metrics) -> tuple[str, ...]:
        if metrics is None or metrics == "all":
            return self.METRICS
        if isinstance(metrics, str):
            metrics = [metrics]
        result = []
        for item in metrics:
            item = str(item)
            if item.lower() == "all":
                return self.METRICS
            if item.upper() in ("K", "C", "H"):
                found = [m for m in self.METRICS if self.GROUPS[m] == item.upper()]
            elif item.lower() == "alignment":
                found = ["A_shift"]
            elif item in self.METRICS:
                found = [item]
            elif item.upper() in self.METRICS:
                found = [item.upper()]
            else:
                raise ValueError(f"Unknown metric {item!r}. Available: {self.METRICS}")
            for name in found:
                if name not in result:
                    result.append(name)
        if not result:
            raise ValueError("No metrics selected")
        return tuple(result)

    def _forward(self, snapshot: dict[str, np.ndarray], inputs: np.ndarray) -> np.ndarray:
        param_names = (
            "embedding.weight", "mlp.0.weight", "mlp.0.bias",
            "mlp.2.weight", "mlp.2.bias", "mlp.4.weight", "mlp.4.bias",
        )
        weights = {key: torch.as_tensor(snapshot[key], device=self.device) for key in param_names}
        batches = []
        with torch.inference_mode():
            for batch in np.array_split(inputs, max(1, (len(inputs) + self.batch_size - 1) // self.batch_size)):
                if len(batch) == 0:
                    continue
                x = torch.as_tensor(batch, dtype=torch.long, device=self.device)
                h = F.embedding(x, weights["embedding.weight"]).flatten(start_dim=1)
                h = F.relu(F.linear(h, weights["mlp.0.weight"], weights["mlp.0.bias"]))
                h = F.relu(F.linear(h, weights["mlp.2.weight"], weights["mlp.2.bias"]))
                z = F.linear(h, weights["mlp.4.weight"], weights["mlp.4.bias"])
                batches.append(z.cpu().numpy())
        return np.concatenate(batches, axis=0).astype(np.float64, copy=False)

    @staticmethod
    def _probabilities(logits: np.ndarray) -> np.ndarray:
        z = logits - np.max(logits, axis=1, keepdims=True)
        exps = np.exp(z)
        prob = exps / exps.sum(axis=1, keepdims=True)
        # Bare H3 takes probabilities; guard against log(0) from extreme logits.
        return np.clip(prob, np.finfo(np.float64).tiny, 1.0)

    @staticmethod
    def _mean_valid(values: list[float]) -> tuple[float, int]:
        valid = np.asarray(values, dtype=np.float64)
        valid = valid[np.isfinite(valid)]
        return (float(valid.mean()), len(valid)) if len(valid) else (float("nan"), 0)

    def _select_data(self, archive: h5py.File, split: str):
        ds = archive["dataset"]
        if split == "test":
            return ds["X_test"][:], ds["y_test"][:]
        if split == "train_clean":
            return ds["X_train"][:], ds["y_train_clean"][:]
        if split == "train_noisy":
            return ds["X_train"][:], ds["y_train"][:]
        if split == "all_clean":
            return ds["all_inputs"][:], ds["all_clean_labels"][:]
        raise ValueError("split must be test, train_clean, train_noisy, or all_clean")

    def _fixed_path_pairs(self, all_inputs: np.ndarray, path_count: int, path_seed: int):
        if path_count < 1:
            raise ValueError("path_count must be >=1")
        rng = np.random.default_rng(path_seed)
        ix = rng.integers(0, len(all_inputs), size=(path_count, 2))
        same = ix[:, 0] == ix[:, 1]
        ix[same, 1] = (ix[same, 1] + 1) % len(all_inputs)
        return all_inputs[ix]  # [paths, 2 endpoints, 2 token IDs]

    def _c_metrics(self, state: dict[str, np.ndarray], selected: set[str],
                   path_pairs: np.ndarray, path_samples: int) -> dict[str, tuple[float, dict]]:
        emb = np.asarray(state["embedding.weight"], dtype=np.float64)
        w0 = np.asarray(state["mlp.0.weight"], dtype=np.float64)
        b0 = np.asarray(state["mlp.0.bias"], dtype=np.float64)
        w2 = np.asarray(state["mlp.2.weight"], dtype=np.float64)
        b2 = np.asarray(state["mlp.2.bias"], dtype=np.float64)
        w4 = np.asarray(state["mlp.4.weight"], dtype=np.float64)
        b4 = np.asarray(state["mlp.4.bias"], dtype=np.float64)
        t = np.linspace(0, 1, path_samples)[:, None]
        all_values = {m: [] for m in ("C1", "C2", "C3") if m in selected}
        for endpoints in path_pairs:
            a, b = [np.concatenate((emb[int(pair[0])], emb[int(pair[1])])) for pair in endpoints]
            length = float(np.linalg.norm(b - a))
            if length <= 0:
                continue
            path = a[None, :] * (1 - t) + b[None, :] * t
            pre1 = path @ w0.T + b0
            hidden1 = np.maximum(pre1, 0)
            pre2 = hidden1 @ w2.T + b2
            hidden2 = np.maximum(pre2, 0)
            masks = np.concatenate((pre1 > 0, pre2 > 0), axis=1)
            if "C1" in selected:
                all_values["C1"].append(C.folding_density(masks, length))
            if "C2" in selected:
                logits = hidden2 @ w4.T + b4
                all_values["C2"].append(C.folding_intensity(logits, length / (path_samples - 1)))
            if "C3" in selected:
                flips = np.any(masks[1:] != masks[:-1], axis=1).astype(float)
                all_values["C3"].append(C.folding_regularity(flips))
        results = {}
        for metric, values in all_values.items():
            mean, count = self._mean_valid(values)
            results[metric] = (mean, {"valid_paths": count})
        return results

    def _compute_epoch(self, state, metrics, data, *, split: str,
                       path_pairs, path_samples: int, k4_representation: str):
        requested = set(metrics)
        result = {"K": {}, "C": {}, "H": {}, "alignment": {}}
        if "K1" in requested or "K2" in requested:
            # One result PER MATRIX, rather than ambiguously averaging layers.
            for name in ("embedding.weight", "mlp.0.weight", "mlp.2.weight", "mlp.4.weight"):
                label = name.replace(".", "_")
                if "K1" in requested:
                    result["K"][f"K1_{label}"] = (K.weight_entropy(state[name]), {})
                if "K2" in requested:
                    result["K"][f"K2_{label}"] = (K.spectral_entropy(state[name]), {})
        if "K3" in requested:
            weights = [state[f"mlp.{i}.weight"] for i in (0, 2, 4)]
            result["K"]["K3_mlp"] = (K.path_entropy(weights), {})
        if any(m in requested for m in ("C1", "C2", "C3")):
            result["C"].update(self._c_metrics(state, requested, path_pairs, path_samples))
        needs_predictions = bool(requested.intersection({"H1", "H2", "H3", "A_shift"}))
        if needs_predictions:
            x, y = data[split]
            logits = self._forward(state, x)
            predictions = logits.argmax(axis=1)
            if "H1" in requested or "H3" in requested:
                probs = self._probabilities(logits)
                if "H1" in requested:
                    result["H"][f"H1_{split}"] = (H.output_entropy(probs), {})
                if "H3" in requested:
                    result["H"][f"H3_{split}"] = (H.cross_entropy(probs, y), {})
            if "H2" in requested:
                result["H"][f"H2_{split}"] = (H.residual_entropy(predictions, y, modulus=self.modulus), {})
            if "A_shift" in requested:
                result["alignment"][f"A_shift_{split}"] = (H.shifted_accuracy(predictions, y, modulus=self.modulus), {})
        if "K4" in requested:
            grid_inputs = data["all_inputs"]
            grid_logits = self._forward(state, grid_inputs)
            if k4_representation == "probabilities":
                grid_logits = self._probabilities(grid_logits)
            if len(grid_inputs) != self.modulus**2:
                raise ValueError("K4 requires complete [modulus,modulus] input grid")
            if (np.unique(grid_inputs, axis=0).shape[0] != self.modulus**2):
                raise ValueError("K4 requires distinct input pairs")
            grid = np.empty((self.modulus, self.modulus, self.modulus), dtype=np.float64)
            grid[grid_inputs[:, 0], grid_inputs[:, 1], :] = grid_logits
            spectrum = np.fft.fft2(grid, axes=(0, 1))
            result["K"][f"K4_{k4_representation}"] = (K.functional_spectral_entropy(spectrum), {})
        return result

    def run(self, metrics="all", epochs="first_last", *, split="test", path_count: int = 32,
            path_samples: int = 129, path_seed: int = 42, k4_representation="logits",
            overwrite: bool = False, verbose: bool = True) -> pd.DataFrame:
        """Calculate selected metrics and SAVE them inside the source HKC_data.h5.

        Example selections:
          metrics='all' or ['K','H'] or ['K1','K4','C1','A_shift']
          epochs='first_last' (default) or 'all' or [0, 50, 100]

        C1/C2/C3 average results over fixed, seeded token-pair paths that
        become straight lines in the *current epoch's* embedding space.
        K3 covers only the dense MLP layers, not embedding lookup or ReLU gates.
        K4 applies 2-D FFT to the 97x97 input grid for each of 97 output logits
        (or probabilities); the bare metric computes entropy over all bins.
        """
        selected = self._resolve_metrics(metrics)
        selected_epochs = self._resolve_epochs(epochs)
        if k4_representation not in ("logits", "probabilities"):
            raise ValueError("k4_representation must be logits or probabilities")
        if path_samples < 3:
            raise ValueError("path_samples must be >=3")
        with h5py.File(self.path, "r") as archive:
            data = {"all_inputs": archive["dataset/all_inputs"][:]}
            if any(m in selected for m in ("H1", "H2", "H3", "A_shift")):
                data[split] = self._select_data(archive, split)
        paths = None
        if any(m in selected for m in ("C1", "C2", "C3")):
            paths = self._fixed_path_pairs(data["all_inputs"], path_count, path_seed)
        params = {
            "split": split, "path_count": int(path_count), "path_samples": int(path_samples),
            "path_seed": int(path_seed), "k4_representation": k4_representation,
            "code": "HKCController-v1", "C3_signal": "per-segment any ReLU flip; DC included",
        }
        for epoch in selected_epochs:
            state = self.load_snapshot(epoch)
            computed = self._compute_epoch(
                state, selected, data, split=split, path_pairs=paths,
                path_samples=path_samples, k4_representation=k4_representation,
            )
            with h5py.File(self.path, "r+") as archive:
                for category, measurements in computed.items():
                    if not measurements:
                        continue
                    group = archive.require_group(f"metrics/{category}/epoch_{epoch:05d}")
                    for metric_name, (value, extra) in measurements.items():
                        settings = {}
                        if metric_name.startswith("C"):
                            settings = {key: params[key] for key in ("path_count", "path_samples", "path_seed", "C3_signal", "code")}
                        elif metric_name.startswith("K4"):
                            settings = {"k4_representation": k4_representation, "axes": [0, 1], "code": params["code"]}
                        elif category in ("H", "alignment"):
                            settings = {"split": split, "code": params["code"]}
                        else:
                            settings = {"code": params["code"]}
                        if metric_name in group:
                            old_settings = json.loads(group[metric_name].attrs.get("settings_json", "{}"))
                            if not overwrite:
                                if old_settings != settings:
                                    raise ValueError(f"Existing result {metric_name} epoch {epoch} has different settings; pass overwrite=True")
                                continue
                            del group[metric_name]
                        dataset = group.create_dataset(metric_name, data=float(value))
                        dataset.attrs["settings_json"] = json.dumps(settings, sort_keys=True)
                        for key, entry in extra.items():
                            dataset.attrs[key] = entry
            if verbose:
                print(f"Epoch {epoch}: saved {sum(len(x) for x in computed.values())} measurements -> {self.path.name}")
        return self.results_table()

    def results_table(self, *, include_history: bool = True) -> pd.DataFrame:
        """Return a wide DataFrame with one row per saved epoch; no CSV created."""
        records: dict[int, dict[str, float]] = {}
        with h5py.File(self.path, "r") as archive:
            for category in ("K", "C", "H", "alignment"):
                path = f"metrics/{category}"
                if path not in archive:
                    continue
                for epoch_key, group in archive[path].items():
                    if not isinstance(group, h5py.Group) or not epoch_key.startswith("epoch_"):
                        continue
                    epoch = int(epoch_key.removeprefix("epoch_"))
                    row = records.setdefault(epoch, {"epoch": epoch})
                    for metric_name, entry in group.items():
                        if isinstance(entry, h5py.Dataset):
                            row[f"{category}.{metric_name}"] = float(entry[()])
            if include_history and "history/evaluations" in archive:
                for hist in archive["history/evaluations"][:]:
                    epoch = int(hist["epoch"])
                    row = records.setdefault(epoch, {"epoch": epoch})
                    for name in hist.dtype.names:
                        if name != "epoch":
                            row[f"history.{name}"] = float(hist[name])
        return pd.DataFrame(records.values()).sort_values("epoch").reset_index(drop=True) if records else pd.DataFrame(columns=["epoch"])
