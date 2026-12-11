"""Independent CPU process with batch-safe cooperative pause/cancel protocol."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import math
import multiprocessing
from pathlib import Path
import queue
import threading
import time
import uuid

ACTIVE = {"running", "pause_requested", "paused", "cancelling"}
METHOD_LABEL = "全谱 MLP＋GRU（六维力）"
DRIFT_METHOD_LABEL = "寻峰漂移 MLP＋GRU（六维力）"
TIMEXER_METHOD = "timexer_forecast"
TIMEXER_METHOD_LABEL = "TimeXer（六轴力预测实验）"
TSMIXER_METHOD = "tsmixer_forecast"
TSMIXER_METHOD_LABEL = "TSMixer（六轴力预测实验）"
FORECAST_METHODS = {TIMEXER_METHOD, TSMIXER_METHOD}
FORECAST_LABELS = {TIMEXER_METHOD: TIMEXER_METHOD_LABEL, TSMIXER_METHOD: TSMIXER_METHOD_LABEL}
FORECAST_KINDS = {TIMEXER_METHOD: "timexer_forecaster", TSMIXER_METHOD: "tsmixer_forecaster"}
DEFAULTS = {"epochs": 100, "batch_size": 32, "learning_rate": .001, "patience": 10,
            "seed": 1701, "cpu_threads": 2, "position_loss_weight": 1., "wrench_loss_weight": 1.,
            "max_spectrum_gap_ms": 120, "adapt_legacy_unloaded": False,
            "training_mode": "scratch", "base_model_id": None, "method": "spectral_gru"}


def checked_options(options):
    value = dict(options or {})
    method = value.get("method", "spectral_gru")
    if not isinstance(method, str) or method not in {"spectral_gru", "drift_gru", *FORECAST_METHODS}:
        raise ValueError("不支持的序列训练方法")
    if method == TSMIXER_METHOD:
        allowed = {"method", "context_length", "prediction_length", "epochs", "batch_size", "learning_rate",
                   "patience", "seed", "cpu_threads", "mixer_dim", "mixer_layers", "dropout",
                   "max_spectrum_gap_ms", "position_loss_weight"}
        if set(value) - allowed:
            raise ValueError("未知 TSMixer 训练参数")
        defaults = {"method": TSMIXER_METHOD, "context_length": 64, "prediction_length": 8,
                    "epochs": 100, "batch_size": 32, "learning_rate": .001, "patience": 10,
                    "seed": 1701, "cpu_threads": 2, "mixer_dim": 64, "mixer_layers": 2,
                    "dropout": .1, "max_spectrum_gap_ms": 120., "position_loss_weight": 1.,
                    "training_mode": "scratch", "base_model_id": None, "adapt_legacy_unloaded": False}
        value = {**defaults, **value}
        for key, low, high in (("context_length", 16, 512), ("prediction_length", 1, 128),
                               ("mixer_dim", 16, 512), ("mixer_layers", 1, 8),
                               ("epochs", 1, 1000), ("batch_size", 1, 1024),
                               ("patience", 1, 1000), ("seed", 0, 2 ** 31 - 1),
                               ("cpu_threads", 1, 8)):
            if type(value[key]) is not int or not low <= value[key] <= high:
                raise ValueError(key + " 超出允许范围")
        if (type(value["dropout"]) not in (int, float) or not math.isfinite(value["dropout"])
            or not 0 <= value["dropout"] < 1):
            raise ValueError("TSMixer dropout 必须在 0 到 1 之间")
        if (type(value["position_loss_weight"]) not in (int, float)
                or not math.isfinite(value["position_loss_weight"])
                or not 1e-6 <= value["position_loss_weight"] <= 100):
            raise ValueError("position_loss_weight 参数超出允许范围")
        if (type(value["learning_rate"]) not in (int, float)
                or not math.isfinite(value["learning_rate"])
                or not 1e-6 <= value["learning_rate"] <= .1):
            raise ValueError("learning_rate 参数超出允许范围")
        if (type(value["max_spectrum_gap_ms"]) not in (int, float)
                or not math.isfinite(value["max_spectrum_gap_ms"])
                or not 40 <= value["max_spectrum_gap_ms"] <= 1000):
            raise ValueError("max_spectrum_gap_ms 参数超出允许范围")
        return value
    if method == TIMEXER_METHOD:
        if set(value) - {"method", "context_length", "prediction_length", "epochs", "batch_size", "learning_rate", "patience", "seed", "cpu_threads", "model_dim", "attention_heads", "encoder_layers", "feed_forward_dim", "patch_length", "dropout", "max_spectrum_gap_ms", "position_loss_weight"}:
            raise ValueError("未知 TimeXer 训练参数")
        for key, low, high in (("context_length", 16, 512), ("prediction_length", 1, 128),
                               ("model_dim", 16, 512), ("attention_heads", 1, 16),
                               ("encoder_layers", 1, 8), ("feed_forward_dim", 32, 2048),
                               ("patch_length", 1, 64)):
            if key in value and (type(value[key]) is not int or not low <= value[key] <= high):
                raise ValueError(key + " 超出允许范围")
        if "context_length" in value and "patch_length" in value and value["context_length"] % value["patch_length"]:
            raise ValueError("TimeXer 历史窗口长度必须能被分块长度整除")
        if "dropout" in value and (type(value["dropout"]) not in (int, float) or not math.isfinite(value["dropout"]) or not 0 <= value["dropout"] < 1):
            raise ValueError("TimeXer dropout 必须在 0 到 1 之间")
        if "position_loss_weight" in value and (type(value["position_loss_weight"]) not in (int, float)
                or not math.isfinite(value["position_loss_weight"]) or not 1e-6 <= value["position_loss_weight"] <= 100):
            raise ValueError("position_loss_weight 参数超出允许范围")
        base = {"method": TIMEXER_METHOD, "context_length": 64, "prediction_length": 8, "epochs": 100,
                "batch_size": 32, "learning_rate": .001, "patience": 10, "seed": 1701, "cpu_threads": 2,
                "model_dim": 64, "attention_heads": 4, "encoder_layers": 2, "feed_forward_dim": 128,
                "patch_length": 8, "dropout": .1, "max_spectrum_gap_ms": 120., "position_loss_weight": 1.,
                "training_mode": "scratch", "base_model_id": None, "adapt_legacy_unloaded": False}
        base.update(value)
        value = base
        if value["training_mode"] != "scratch" or value.get("base_model_id") is not None:
            raise ValueError("TimeXer 当前仅支持独立从头训练")
        if type(value.get("adapt_legacy_unloaded")) is not bool:
            raise ValueError("TimeXer 旧会话无载适配开关必须为布尔值")
        for key, low, high in (("epochs", 1, 1000), ("batch_size", 1, 1024), ("patience", 1, 1000),
                               ("seed", 0, 2 ** 31 - 1), ("cpu_threads", 1, 8)):
            if type(value[key]) is not int or not low <= value[key] <= high:
                raise ValueError(key + " 参数超出允许范围")
        for key, low, high in (("context_length", 16, 512), ("prediction_length", 1, 128),
                               ("model_dim", 16, 512), ("attention_heads", 1, 16),
                               ("encoder_layers", 1, 8), ("feed_forward_dim", 32, 2048),
                               ("patch_length", 1, 64)):
            if type(value[key]) is not int or not low <= value[key] <= high:
                raise ValueError(key + " 超出允许范围")
        if value["context_length"] % value["patch_length"]:
            raise ValueError("TimeXer 历史窗口长度必须能被分块长度整除")
        if not math.isfinite(value["dropout"]) or not 0 <= value["dropout"] < 1:
            raise ValueError("TimeXer dropout 必须在 0 到 1 之间")
        if value["model_dim"] % value["attention_heads"]:
            raise ValueError("TimeXer 模型维度必须能被注意力头数整除")
        return value
    if "lr" in value:
        value.setdefault("learning_rate", value.pop("lr"))
    if set(value) - set(DEFAULTS):
        raise ValueError("未知全谱训练参数：" + "、".join(sorted(set(value) - set(DEFAULTS))))
    mode = value.get("training_mode", "scratch")
    if not isinstance(mode, str) or mode not in {"scratch", "finetune"}:
        raise ValueError("训练模式只允许从头训练或继承权重微调")
    base = value.get("base_model_id")
    if mode == "scratch" and base is not None:
        raise ValueError("从头训练不能指定父模型")
    if mode == "finetune":
        from .model_history import model_id
        if model_id(base)[0] != "S":
            raise ValueError("继承微调只接受已保存的全谱 S 模型")
        value.setdefault("learning_rate", .0001)
    value = {**DEFAULTS, **value}
    for key, low, high in (("epochs", 1, 1000), ("batch_size", 1, 1024), ("patience", 1, 1000),
                           ("seed", 0, 2 ** 31 - 1), ("cpu_threads", 1, 8)):
        if type(value[key]) is not int or not low <= value[key] <= high:
            raise ValueError(key + " 参数超出允许范围")
    for key, low, high in (("learning_rate", 1e-6, .1), ("position_loss_weight", 0., 100.),
                           ("wrench_loss_weight", 0., 100.), ("max_spectrum_gap_ms", 40., 1000.)):
        if type(value[key]) not in (int, float) or not math.isfinite(value[key]) or not low <= value[key] <= high:
            raise ValueError(key + " 参数超出允许范围")
    if value["position_loss_weight"] == value["wrench_loss_weight"] == 0:
        raise ValueError("位置和六维损失权重不能同时为零")
    if type(value["adapt_legacy_unloaded"]) is not bool:
        raise ValueError("旧会话无载适配开关必须为布尔值")
    if method == "drift_gru" and value["max_spectrum_gap_ms"] > 120:
        raise ValueError("九路漂移的源帧连续性间隔不能超过 120 ms")
    return value


class _Cancelled(Exception):
    pass


class _Control:
    def __init__(self, commands, events):
        self.commands, self.events = commands, events
        self.reasons = set()
        self.cancelled = False
        self.was_paused = False

    def _drain(self):
        while True:
            try:
                command = self.commands.get_nowait()
            except queue.Empty:
                break
            if command.get("action") == "cancel":
                self.cancelled = True
            elif command.get("action") == "pause_reasons":
                self.reasons = set(command["reasons"])

    def checkpoint(self):
        self._drain()
        if self.cancelled:
            raise _Cancelled()
        while self.reasons:
            if not self.was_paused:
                self.events.put({"status": "paused", "pause_reasons": sorted(self.reasons), "stage": "paused"})
                self.was_paused = True
            time.sleep(.04)
            self._drain()
            if self.cancelled:
                raise _Cancelled()
        if self.was_paused:
            self.events.put({"status": "running", "pause_reasons": [], "stage": "resuming"})
            self.was_paused = False


def _metrics(data, indices, logits, predictions, contact_probabilities=None):
    import numpy as np
    from .spectral_model import AXES, UNITS, CONTACT_DEFINITION
    positions = data["position"][indices]
    pos_valid = data["position_mask"][indices]
    force_valid = data["wrench_mask"][indices]
    guesses = logits.argmax(1)
    confusion = np.zeros((25, 25), dtype=np.int64)
    for truth, guess in zip(positions[pos_valid], guesses[pos_valid]):
        confusion[truth, guess] += 1
    point_count = confusion.sum(1)
    recall = {f"P{index + 1:02d}": float(confusion[index, index] / count) if count else None
              for index, count in enumerate(point_count)}
    truth = data["wrench"][indices]
    error = predictions - truth

    def force_report(mask):
        if not mask.any():
            return {"count": 0, "mae": None, "rmse": None}
        selected = error[mask]
        return {"count": int(mask.sum()), "mae": np.abs(selected).mean(0).tolist(),
                "rmse": np.sqrt(np.square(selected).mean(0)).tolist()}

    phases = np.asarray([data["windows"][index]["phase"] for index in indices])
    force_norm = np.linalg.norm(truth[:, :3], axis=1)
    report = {"window_count": len(indices), "position_count": int(pos_valid.sum()),
              "position_accuracy": float((guesses[pos_valid] == positions[pos_valid]).mean()) if pos_valid.any() else None,
              "confusion_matrix": confusion.tolist(), "point_recall": recall,
              "axes": AXES, "units": UNITS, "wrench": force_report(force_valid),
              "by_phase": {phase: force_report(force_valid & (phases == phase)) for phase in sorted(set(phases))},
              "by_force_norm_N": {f"{low:g}–{high:g}": force_report(force_valid & (force_norm >= low) & (force_norm < high))
                                  for low, high in ((0, .1), (.1, 1), (1, 3), (3, 5), (5, float("inf")))}}
    report["position_by_force_norm_N"] = {}
    for low, high in ((0, .1), (.1, 1), (1, 3), (3, 5), (5, float("inf"))):
        mask = pos_valid & (force_norm >= low) & (force_norm < high)
        report["position_by_force_norm_N"][f"{low:g}–{high:g}"] = {
            "count": int(mask.sum()),
            "accuracy": float((guesses[mask] == positions[mask]).mean()) if mask.any() else None}
    if contact_probabilities is not None:
        valid = data["contact_mask"][indices]
        targets = data["contact"][indices] > .5
        positive, negative = valid & targets, valid & ~targets
        accepted = contact_probabilities >= CONTACT_DEFINITION["on_probability"]
        retained = contact_probabilities >= CONTACT_DEFINITION["off_probability"]
        report["contact"] = {
            "definition": dict(CONTACT_DEFINITION), "count": int(valid.sum()),
            "contact_count": int(positive.sum()), "no_contact_count": int(negative.sum()),
            "decision_rule": "fresh_state_on_probability; retention_reported_separately",
            "accuracy": float((accepted[valid] == targets[valid]).mean()) if valid.any() else None,
            "contact_recall": float(accepted[positive].mean()) if positive.any() else None,
            "no_contact_false_positive_rate": float(accepted[negative].mean()) if negative.any() else None,
            "no_contact_retention_rate": float(retained[negative].mean()) if negative.any() else None,
            "brier_score": float(np.square(contact_probabilities[valid] - targets[valid]).mean()) if valid.any() else None,
            "true_positive": int((accepted & positive).sum()), "false_positive": int((accepted & negative).sum()),
            "true_negative": int((~accepted & negative).sum()), "false_negative": int((~accepted & positive).sum())}
    return report


def _forecast_window_refs(data, context, horizon, max_gap_ms, checkpoint=None, progress=None):
    windows = data["windows"]
    by_trial = {}
    for index, row in enumerate(windows):
        if data["wrench_mask"][index] and row.get("sync", {}).get("valid"):
            by_trial.setdefault(row["trial_id"], []).append(index)
    for indices in by_trial.values():
        indices.sort(key=lambda index: windows[index]["stamp"])

    window_size = context + horizon
    candidate_total = sum(max(0, len(indices) - window_size + 1) for indices in by_trial.values())
    window_refs, identities = [], []
    rejected_gap = 0
    processed = 0
    max_gap_ns = max_gap_ms * 1e6

    for trial_id, indices in sorted(by_trial.items()):
        count = len(indices)
        candidate_count = max(0, count - window_size + 1)
        if not candidate_count:
            continue
        gap_prefix, frame_prefix = [0], [0]
        for left, right in zip(indices, indices[1:]):
            left_row, right_row = windows[left], windows[right]
            gap = right_row["stamp"] - left_row["stamp"]
            gap_prefix.append(gap_prefix[-1] + (not 0 < gap <= max_gap_ns))
            frame_prefix.append(frame_prefix[-1] +
                                (left_row["frame_ids"][-1] != right_row["frame_ids"][-2]))

        def frame_key(position):
            row = windows[indices[position]]
            return trial_id, row["stream_epoch"], row["frame_ids"][-1]

        key_counts = {}
        duplicate_keys = 0
        for position in range(window_size):
            key = frame_key(position)
            previous = key_counts.get(key, 0)
            duplicate_keys += previous > 0
            key_counts[key] = previous + 1

        for start in range(candidate_count):
            if checkpoint and start % 1024 == 0:
                checkpoint()
            end = start + window_size
            has_gap = gap_prefix[end - 1] != gap_prefix[start]
            has_frame_break = frame_prefix[end - 1] != frame_prefix[start]
            if has_gap:
                rejected_gap += 1
            elif not has_frame_break and not duplicate_keys:
                first_row = windows[indices[start]]
                input_end = windows[indices[start + context - 1]]
                target_end = windows[indices[end - 1]]
                window_refs.append((indices, start))
                identities.append({"trial_id": trial_id, "group_id": first_row["group_id"],
                                   "first_frame": first_row["frame_ids"][-1],
                                   "input_end": input_end["frame_ids"][-1],
                                   "target_end": target_end["frame_ids"][-1]})

            if end < count:
                removed = frame_key(start)
                removed_count = key_counts[removed]
                duplicate_keys -= removed_count > 1
                if removed_count == 1:
                    del key_counts[removed]
                else:
                    key_counts[removed] = removed_count - 1
                added = frame_key(end)
                added_count = key_counts.get(added, 0)
                duplicate_keys += added_count > 0
                key_counts[added] = added_count + 1

            processed += 1
            if progress and (processed % 8192 == 0 or processed == candidate_total):
                progress(processed, candidate_total)

    return window_refs, identities, rejected_gap


def _forecast_training_point_labels(window_refs, selected_indices, point_labels, context):
    return [int(point_labels[window_refs[int(index)][0][window_refs[int(index)][1] + context - 1]])
            for index in selected_indices]


def _forecast_worker(userdata, job_id, session_ids, options, control, events):
    """Standalone offline forecasting path; it never publishes a live-inference artifact."""
    import numpy as np
    from .spectral_data import load_dataset, _check
    from .spectral_model import AXES, UNITS, torch_module, canonical_digest
    import json
    import os
    import uuid
    from datetime import datetime, timezone
    from pathlib import Path

    method = options["method"]
    is_tsmixer = method == TSMIXER_METHOD
    model_kind = FORECAST_KINDS[method]
    torch = torch_module()
    torch.set_num_threads(options["cpu_threads"])
    torch.manual_seed(options["seed"])
    np.random.seed(options["seed"])
    events.put({"status": "running", "stage": "scanning", "progress_percent": 2,
                "message": "正在核验完整原始会话并构建因果预测窗口"})
    def report_source_progress(record):
        session_index = record.get("session_index", 1)
        session_count = max(1, record.get("session_count", len(session_ids)))
        progress = 2. + 10. * min(1., session_index / session_count)
        details = []
        if record.get("records_read") is not None:
            total = record.get("records_total")
            details.append(f"{record['records_read']:,}/{total:,} 条" if total else f"{record['records_read']:,} 条")
        if record.get("bytes_processed") is not None:
            details.append(f"{record['bytes_processed'] / (1024 * 1024):.0f} MB")
        message = f"读取/核验会话 {session_index}/{session_count} · {record.get('phase', '正在处理')}"
        if details:
            message += " · " + "、".join(details)
        if record.get("windows") is not None:
            message += f" · 已重建 {record['windows']:,} 个短序列窗口"
        events.put({"stage": "preparing", "progress_percent": progress, "message": message})

    data = load_dataset(userdata, session_ids, {**options, "method": "spectral_gru"}, checkpoint=control.checkpoint,
                        progress=report_source_progress)
    control.checkpoint()
    context, horizon = options["context_length"], options["prediction_length"]
    events.put({"stage": "preparing", "progress_percent": 12,
                "message": "正在按完整试次检查预测窗口连续性"})
    window_indices, identities, rejected_gap = _forecast_window_refs(
        data, context, horizon, options["max_spectrum_gap_ms"], checkpoint=control.checkpoint,
        progress=lambda done, total: events.put({
            "stage": "preparing", "progress_percent": 12. + 9. * done / max(1, total),
            "message": f"正在检查连续预测窗口 · {done:,}/{total:,}"}))
    point_labels = np.full(len(data["windows"]), -1, dtype=np.int64)
    point_mask = np.zeros(len(data["windows"]), dtype=bool)
    point_mask[data["position_mask"]] = True
    point_labels[data["position_mask"]] = data["position"][data["position_mask"]]
    negative_mask = np.asarray(data["contact_mask"], dtype=bool) & (np.asarray(data["contact"]) == 0)
    for index in np.flatnonzero(negative_mask):
        row = data["windows"][index]
        explicit = row.get("sample_label") == "no_contact"
        trusted_unloaded = row.get("phase") in {"unloaded", "preload", "waiting_contact", "recovery"}
        if explicit or trusted_unloaded:
            point_labels[index] = 25
            point_mask[index] = True
    if not window_indices:
        raise ValueError("没有足够长且连续的同步六轴力窗口；请减少历史窗口/预测步长或补充数据")
    groups = [data["split"]["assignments"][identity["group_id"]] for identity in identities]
    splits = np.asarray(groups)
    train_idx, val_idx = np.flatnonzero(splits == "train"), np.flatnonzero(splits == "validation")
    train_point_labels = np.asarray(
        _forecast_training_point_labels(window_indices, train_idx, point_labels, context), dtype=np.int64)
    has_point_supervision = bool(np.any(train_point_labels >= 0))
    if not has_point_supervision:
        raise ValueError("固定训练分组中没有可信按压点位或明确无接触标签，不能训练点位识别头")
    missing_point_classes = [f"P{label + 1:02d}" for label in range(25) if not np.any(train_point_labels == label)]
    if not np.any(train_point_labels == 25):
        missing_point_classes.append("NO_CONTACT")

    def make_batch(indices):
        batch_x = np.empty((len(indices), context, 518), dtype=np.float32)
        batch_y = np.empty((len(indices), horizon, 6), dtype=np.float32)
        batch_point = np.full(len(indices), -1, dtype=np.int64)
        batch_point_mask = np.zeros(len(indices), dtype=bool)
        for row_index, window_index in enumerate(indices):
            trial_indices, start = window_indices[int(window_index)]
            subset = trial_indices[start:start + context + horizon]
            batch_x[row_index, :, :512] = data["x"][subset[:context], -1]
            batch_x[row_index, :, 512:] = data["wrench"][subset[:context]]
            batch_y[row_index] = data["wrench"][subset[context:context + horizon]]
            target = subset[context - 1]
            if data["wrench_mask"][target] and point_mask[target]:
                batch_point[row_index] = point_labels[target]
                batch_point_mask[row_index] = True
        return batch_x, batch_y, batch_point, batch_point_mask

    # Compute normalization statistics without materializing the overlapping windows.
    x_sum = np.zeros(518, dtype=np.float64)
    x_square_sum = np.zeros(518, dtype=np.float64)
    x_count = 0
    y_sum = np.zeros(6, dtype=np.float64)
    y_square_sum = np.zeros(6, dtype=np.float64)
    y_count = 0
    stats_batch_size = max(1, min(options["batch_size"], 256))
    events.put({"stage": "preparing", "progress_percent": 21., "message": "正在计算训练集归一化参数"})
    for offset in range(0, len(train_idx), stats_batch_size):
        control.checkpoint()
        batch_x, batch_y, _batch_point, _batch_point_mask = make_batch(train_idx[offset:offset + stats_batch_size])
        x_flat, y_flat = batch_x.reshape(-1, 518), batch_y.reshape(-1, 6)
        x_sum += x_flat.sum(axis=0, dtype=np.float64)
        x_square_sum += np.square(x_flat, dtype=np.float64).sum(axis=0)
        x_count += len(x_flat)
        y_sum += y_flat.sum(axis=0, dtype=np.float64)
        y_square_sum += np.square(y_flat, dtype=np.float64).sum(axis=0)
        y_count += len(y_flat)
        processed = min(len(train_idx), offset + stats_batch_size)
        events.put({"stage": "preparing", "progress_percent": 21. + 4. * processed / max(1, len(train_idx)),
                "message": f"正在计算训练集归一化参数 · {processed:,}/{len(train_idx):,} 个窗口"})
    x_mean = (x_sum / x_count).astype(np.float32)
    x_std = np.sqrt(np.maximum(0., x_square_sum / x_count - np.square(x_mean.astype(np.float64))))
    x_std = np.maximum(x_std, np.asarray([1.] * 512 + [.05] * 3 + [.001] * 3, dtype=np.float32)).astype(np.float32)
    y_mean = (y_sum / y_count).astype(np.float32)
    y_scale = np.sqrt(np.maximum(0., y_square_sum / y_count - np.square(y_mean.astype(np.float64))))
    y_scale = np.maximum(y_scale, np.asarray([.05, .05, .05, .001, .001, .001], dtype=np.float32)).astype(np.float32)

    def tensor_batch(indices):
        batch_x, batch_y, batch_point, batch_point_mask = make_batch(indices)
        batch_x -= x_mean
        batch_x /= x_std
        batch_y -= y_mean
        batch_y /= y_scale
        return (torch.from_numpy(batch_x), torch.from_numpy(batch_y),
                torch.from_numpy(batch_point), torch.from_numpy(batch_point_mask))

    # Vendored model module is registered lazily in the same environment.
    if is_tsmixer:
        from .tsmixer_model import build_network
        config = {key: options[key] for key in ("context_length", "prediction_length", "mixer_dim", "mixer_layers", "dropout")}
    else:
        from .timexer_model import build_network
        config = {key: options[key] for key in ("context_length", "prediction_length", "model_dim", "attention_heads",
                                                 "encoder_layers", "feed_forward_dim", "patch_length", "dropout")}
    config["position_head"] = True
    network = build_network(config).float().cpu()
    optimizer = torch.optim.Adam(network.parameters(), lr=options["learning_rate"])
    generator = torch.Generator().manual_seed(options["seed"])
    history, best_state, best_loss, wait = [], None, float("inf"), 0
    for epoch in range(1, options["epochs"] + 1):
        control.checkpoint()
        network.train()
        permutation = torch.randperm(len(train_idx), generator=generator).numpy()
        total = 0.
        batches = [permutation[start:start + options["batch_size"]]
                   for start in range(0, len(train_idx), options["batch_size"])]
        for batch_number, batch_positions in enumerate(batches, 1):
            control.checkpoint()
            selected = train_idx[batch_positions]
            x_batch, y_batch, point_batch, point_mask_batch = tensor_batch(selected)
            optimizer.zero_grad(set_to_none=True)
            wrench_prediction, point_logits = network(x_batch)
            wrench_loss = torch.nn.functional.smooth_l1_loss(wrench_prediction, y_batch)
            if point_mask_batch.any():
                point_loss = torch.nn.functional.cross_entropy(point_logits[point_mask_batch], point_batch[point_mask_batch])
            else:
                point_loss = point_logits.sum() * 0.
            loss = wrench_loss + options["position_loss_weight"] * point_loss
            if not torch.isfinite(loss).item():
                raise ValueError(FORECAST_LABELS[method] + "预测损失出现非有限值")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), 5.)
            optimizer.step()
            total += float(loss.detach()) * len(selected)
            events.put({"status": "running", "stage": "training", "epoch": epoch, "epochs": options["epochs"],
                        "batch": batch_number, "batch_count": len(batches),
                        "progress_percent": min(94., 25. + 69. * ((epoch - 1) + batch_number / len(batches)) / options["epochs"]),
                        "message": f"正在训练 {FORECAST_LABELS[method]} · Epoch {epoch}/{options['epochs']}",
                        "train_loss": total / max(1, sum(len(b) for b in batches[:batch_number]))})
        train_loss = total / len(train_idx)
        val_loss = None
        val_wrench_loss = None
        val_point_loss = None
        if len(val_idx):
            network.eval()
            with torch.inference_mode():
                val_loss_sum = 0.
                val_point_loss_sum = 0.
                val_point_count = 0
                for offset in range(0, len(val_idx), options["batch_size"]):
                    control.checkpoint()
                    x_batch, y_batch, point_batch, point_mask_batch = tensor_batch(val_idx[offset:offset + options["batch_size"]])
                    wrench_prediction, point_logits = network(x_batch)
                    val_loss_sum += float(torch.nn.functional.smooth_l1_loss(
                        wrench_prediction, y_batch, reduction="sum"))
                    if point_mask_batch.any():
                        val_point_loss_sum += float(torch.nn.functional.cross_entropy(
                            point_logits[point_mask_batch], point_batch[point_mask_batch], reduction="sum"))
                        val_point_count += int(point_mask_batch.sum())
                wrench_val_loss = val_loss_sum / (len(val_idx) * horizon * 6)
                point_val_loss = val_point_loss_sum / max(1, val_point_count) if val_point_count else None
                val_wrench_loss = wrench_val_loss
                val_loss = wrench_val_loss + options["position_loss_weight"] * (point_val_loss or 0.)
            if val_loss < best_loss - 1e-7:
                best_loss, best_state, wait = val_loss, {k: v.detach().clone() for k,v in network.state_dict().items()}, 0
            else:
                wait += 1
            if wait >= options["patience"]:
                history.append({"epoch": epoch, "train_loss": train_loss, "validation_loss": val_loss})
                break
        history.append({"epoch": epoch, "train_loss": train_loss, "validation_loss": val_loss})
    if best_state is not None:
        network.load_state_dict(best_state)
    network.eval()
    def metrics(indices):
        if not len(indices):
            return None
        absolute_error = np.zeros((horizon, 6), dtype=np.float64)
        squared_error = np.zeros((horizon, 6), dtype=np.float64)
        count = 0
        point_correct, point_count = 0, 0
        no_contact_false_positive, no_contact_count = 0, 0
        point_confusion = np.zeros((26, 26), dtype=np.int64)
        with torch.inference_mode():
            for offset in range(0, len(indices), options["batch_size"]):
                control.checkpoint()
                selected = indices[offset:offset + options["batch_size"]]
                x_batch, y_batch, point_batch, point_mask_batch = tensor_batch(selected)
                wrench_prediction, point_logits = network(x_batch)
                pred = wrench_prediction.numpy() * y_scale + y_mean
                truth = y_batch.numpy() * y_scale + y_mean
                guesses = point_logits.argmax(dim=1)
                if point_mask_batch.any():
                    truths = point_batch[point_mask_batch].numpy()
                    predicted_classes = guesses[point_mask_batch].numpy()
                    np.add.at(point_confusion, (truths, predicted_classes), 1)
                    point_correct += int((predicted_classes == truths).sum())
                    point_count += int(point_mask_batch.sum())
                    negative_mask = point_mask_batch & (point_batch == 25)
                    no_contact_count += int(negative_mask.sum())
                    no_contact_false_positive += int(((guesses != 25) & negative_mask).sum())
                error = pred - truth
                absolute_error += np.abs(error).sum(axis=0)
                squared_error += np.square(error).sum(axis=0)
                count += len(selected)
        mae_by_horizon = (absolute_error / count).tolist()
        rmse_by_horizon = np.sqrt(squared_error / count).tolist()
        point_recall = {("NO_CONTACT" if label == 25 else f"P{label + 1:02d}"): (
            float(point_confusion[label, label] / point_confusion[label].sum()) if point_confusion[label].sum() else None)
            for label in range(26)}
        point_metrics = {"schema": "tsmixer_point_recognition_metrics_v1" if is_tsmixer else "timexer_point_recognition_metrics_v1",
                         "class_count": 26,
                         "label_order": [f"P{i:02d}" for i in range(1, 26)] + ["NO_CONTACT"],
                         "supervision": "trusted_position_mask_plus_trusted_no_contact_masked_ambiguous",
                         "count": point_count,
                         "accuracy": point_correct / point_count if point_count else None,
                         "per_class_recall": point_recall,
                         "confusion_matrix": point_confusion.tolist(),
                         "untrained_classes": missing_point_classes,
                         "no_contact_count": no_contact_count,
                         "no_contact_false_positive_rate": no_contact_false_positive / no_contact_count if no_contact_count else None}
        return {"window_count": len(indices), "horizon": horizon, "axes": AXES,
                "units": UNITS, "mae_by_axis": (absolute_error.sum(axis=0) / (count * horizon)).tolist(),
                "rmse_by_axis": np.sqrt(squared_error.sum(axis=0) / (count * horizon)).tolist(),
                "mae_by_horizon": mae_by_horizon, "rmse_by_horizon": rmse_by_horizon,
                "point_recognition": point_metrics}
    report = {"schema": "tsmixer_multitask_evaluation_v1" if is_tsmixer else "timexer_multitask_evaluation_v2",
              "task": "history_spectrum_and_wrench_to_future_wrench_and_current_point",
              "independent_validation": bool(len(val_idx)),
              "validation_loss": {"combined": val_loss, "wrench_huber": val_wrench_loss,
                                  "point_cross_entropy": val_point_loss},
              "validation_note": "完整试次/基线来源分组留出" if len(val_idx) else "只有一个固定分组，无独立验证；不得报告为泛化性能",
              "train": metrics(train_idx), "validation": metrics(val_idx), "history": history,
              "train_trial_ids": sorted({identities[i]["trial_id"] for i in train_idx}),
              "validation_trial_ids": sorted({identities[i]["trial_id"] for i in val_idx}),
              "train_window_count": len(train_idx), "validation_window_count": len(val_idx),
              "rejected_gap_windows": rejected_gap, "hardware_accuracy_qualified": False,
              "formal_ready": False, "c_batch_used": False}
    control.checkpoint()
    model_id = ("T" if is_tsmixer else "X") + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid.uuid4().hex[:8]
    root = Path(userdata).resolve() / ("tsmixer_models" if is_tsmixer else "timexer_models")
    root.mkdir(parents=True, exist_ok=True)
    candidate = root / (".candidate_" + uuid.uuid4().hex)
    final = root / model_id
    candidate.mkdir()
    try:
        torch.save({k: v.detach().cpu().to(torch.float32) for k,v in network.state_dict().items()}, candidate / "weights.pt")
        with (candidate / "weights.pt").open("r+b") as stream: os.fsync(stream.fileno())
        from .spectral_model import file_digest
        metadata = {"schema": "9fbg_tsmixer_forecast_v1" if is_tsmixer else "9fbg_timexer_forecast_v2",
                "model_kind": model_kind, "method": method, "model_id": model_id,
                "task": "history_spectrum_and_wrench_to_future_wrench_and_current_point",
                    "point_recognition": {"class_count": 26, "label_order": [f"P{i:02d}" for i in range(1, 26)] + ["NO_CONTACT"],
                                          "supervision": "trusted_position_mask_plus_trusted_no_contact_masked_ambiguous",
                                          "minimum_confidence": 0.60,
                                          "untrained_classes": missing_point_classes},
                    "axes": AXES, "units": UNITS, "input_channels": [f"delta_S_{i:03d}" for i in range(512)] + AXES,
                    "history_length": context, "prediction_length": horizon, "sample_rate_hz": data["sample_rate_hz"],
                    "architecture": config, "training_options": options, "normalization": {"x_mean": x_mean.tolist(), "x_scale": x_std.tolist(), "y_mean": y_mean.tolist(), "y_scale": y_scale.tolist()},
                    "acquisition_provenance": data["acquisition_provenance"], "split": data["split"],
                    "evaluation": report, "window_identities_sha256": canonical_digest(identities),
                    "formal_ready": False, "created_utc": datetime.now(timezone.utc).isoformat(), "weights_sha256": file_digest(candidate / "weights.pt"),
                    "license": "MIT", "source_attribution": "Time-Series-Library / THUML @ Tsinghua University"}
        metadata["model_sha256"] = canonical_digest(metadata)
        with (candidate / "metadata.json").open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(metadata, stream, ensure_ascii=False, allow_nan=False, indent=2); stream.flush(); os.fsync(stream.fileno())
        if final.exists():
            raise ValueError(FORECAST_LABELS[method] + "模型编号已存在，拒绝覆盖历史模型")
        os.replace(candidate, final)
    finally:
        if candidate.exists():
            import shutil; shutil.rmtree(candidate)
    events.put({"status": "completed", "stage": "completed", "progress_percent": 100, "model_id": model_id,
                "method": method, "method_label": FORECAST_LABELS[method], "report": report,
                "created_utc": metadata["created_utc"], "message": FORECAST_LABELS[method] + "研究模型已保存"})


def _forecast_entry(userdata, job_id, session_ids, options, commands, events):
    control = _Control(commands, events)
    try:
        from .spectral_finetuning import _source
        from .spectral_data import _digest
        sources = [_source(userdata, sid) for sid in session_ids]
        # Recheck raw provenance before and after fitting; no history or data is rewritten.
        control.checkpoint()
        for source in sources:
            current = _source(userdata, source["session_id"], expected=source, checkpoint=control.checkpoint)
            if any(_digest(Path(userdata) / "calibration_sessions" / source["session_id"] / name, control.checkpoint) != digest
                   for name, digest in current["files"].items()):
                raise ValueError(FORECAST_LABELS[options["method"]] + "训练期间源会话发生变化：" + source["session_id"])
            _forecast_worker(userdata, job_id, session_ids, options, control, events)
        for source in sources:
            current = _source(userdata, source["session_id"], expected=source, checkpoint=control.checkpoint)
            if any(_digest(Path(userdata) / "calibration_sessions" / source["session_id"] / name, control.checkpoint) != digest
                   for name, digest in current["files"].items()):
                raise ValueError(FORECAST_LABELS[options["method"]] + "训练期间源会话发生变化：" + source["session_id"])
    except _Cancelled:
        events.put({"status": "cancelled", "stage": "cancelled", "message": FORECAST_LABELS[options["method"]] + "训练已取消"})
    except Exception as exc:
        events.put({"status": "failed", "stage": "failed", "error": str(exc),
                    "message": FORECAST_LABELS[options["method"]] + "训练失败：" + str(exc)})
    finally:
        events.close(); events.join_thread()


def _worker(userdata, job_id, session_ids, options, commands, events, plan):
    # multiprocessing imports only this module; no server/service/device construction.
    control = _Control(commands, events)
    try:
        control.checkpoint()
        if options.get("method") in FORECAST_METHODS:
            _forecast_worker(userdata, job_id, session_ids, options, control, events)
            return
        from .spectral_data import load_dataset, fit_normalization, training_selection
        from .spectral_model import (torch_module, build_network, masked_losses, save_bundle, canonical_digest,
                                     has_contact_head, CONTACT_DEFINITION)
        from .spectral_finetuning import verify_plan, status_fields
        import numpy as np
        torch = torch_module()
        torch.set_num_threads(options["cpu_threads"])
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        torch.manual_seed(options["seed"])
        np.random.seed(options["seed"])
        events.put({"status": "running", "stage": "scanning", "progress_percent": 1,
                    "message": "正在核验完整原始会话与哈希"})
        parent, network = verify_plan(userdata, plan, checkpoint=control.checkpoint, load_weights=True)
        # load_bundle constrains inference threads; this worker owns its own CPU
        # budget and never shares the online model instance.
        torch.set_num_threads(options["cpu_threads"])
        data = load_dataset(userdata, session_ids, options, checkpoint=control.checkpoint,
                            progress=lambda record: events.put({"stage": "preparing", "progress_percent": 10,
                                                               "source_progress": record}),
                            inherited_split=parent["split"] if parent else None, expected_metadata=parent,
                            new_training_sessions=plan["new_session_ids"] if parent else None)
        control.checkpoint()
        train_indices, sampling = training_selection(data)
        contact_head = has_contact_head(parent) if parent else True
        validation_indices = np.flatnonzero(data["split_labels"] == "validation")
        if any(source["batch"] == "C" for source in data["acquisition_provenance"]["sources"]):
            raise ValueError("C 批保持独立测试用途，不能用于本次训练或调参")
        if not len(train_indices) or not data["position_mask"][train_indices].any():
            raise ValueError("训练集合缺少可信接触点位标签")
        if contact_head:
            if "contact" not in data or "contact_mask" not in data:
                raise ValueError("新版模型缺少接触监督，请重新建立完整数据集")
            supervised = data["contact"][train_indices][data["contact_mask"][train_indices]]
            if not (np.any(supervised == 0) and np.any(supervised == 1)):
                raise ValueError("独立接触头训练必须同时包含可信无接触负样本和真实按压正样本")
        elif any(row.get("sample_label") == "no_contact" for row in data["windows"]):
            raise ValueError("旧版模型没有接触头，不能继承无接触标签；请选从头训练生成新版接触模型")
        if parent:
            new_sources = set(plan["new_session_ids"])
            if not any(data["windows"][index]["trial_id"].split(":", 1)[0] in new_sources and
                       ((data["position_mask"][index] and options["position_loss_weight"] > 0) or
                        (data["wrench_mask"][index] and options["wrench_loss_weight"] > 0) or
                        (contact_head and data["contact_mask"][index])) for index in train_indices):
                raise ValueError("新增会话没有可用于优化的训练窗；请另采合格训练来源，固定验证数据不能转作训练")
            input_normalization = deepcopy(parent["input_normalization"])
            output_normalization = deepcopy(parent["output_normalization"])
        else:
            input_normalization, output_normalization = fit_normalization(data, train_indices)
        x_mean = np.asarray(input_normalization["mean"], dtype=np.float32)
        x_scale = np.asarray(input_normalization["scale"], dtype=np.float32)
        y_mean = np.asarray(output_normalization["mean"], dtype=np.float32)
        y_scale = np.asarray(output_normalization["scale"], dtype=np.float32)
        # Arrays are rebuilt from immutable raw records and never read active JSONL.
        x = torch.from_numpy((data["x"] - x_mean) / x_scale)
        target_y = torch.from_numpy((data["wrench"] - y_mean) / y_scale)
        target_p = torch.from_numpy(data["position"])
        p_mask = torch.from_numpy(data["position_mask"])
        y_mask = torch.from_numpy(data["wrench_mask"])
        target_c = torch.from_numpy(data["contact"]) if contact_head else None
        c_mask = torch.from_numpy(data["contact_mask"]) if contact_head else None
        train_set = torch.utils.data.TensorDataset(torch.from_numpy(train_indices))
        generator = torch.Generator().manual_seed(options["seed"])
        loader = torch.utils.data.DataLoader(train_set, batch_size=options["batch_size"], shuffle=True,
                                            num_workers=0, generator=generator)
        network = (network if parent else build_network(data.get("input_kind", "delta_S"), contact_head=True)).float().cpu()
        optimizer = torch.optim.Adam(network.parameters(), lr=options["learning_rate"])
        best_state, best_loss, best_epoch, wait = None, float("inf"), None, 0
        history = []

        def evaluate(indices):
            logits, predictions, probabilities = [], [], []
            total_p = total_y = total_c = 0.
            count_p = count_y = count_c = 0
            network.eval()
            with torch.inference_mode():
                for begin in range(0, len(indices), options["batch_size"]):
                    control.checkpoint()
                    selected = torch.from_numpy(indices[begin:begin + options["batch_size"]])
                    outputs = network(x[selected])
                    batch_logits, batch_y = outputs[:2]
                    lp, ly = masked_losses(batch_logits, batch_y, target_p[selected], target_y[selected],
                                           p_mask[selected], y_mask[selected])
                    np_, ny_ = int(p_mask[selected].sum()), int(y_mask[selected].sum())
                    total_p += float(lp) * np_
                    total_y += float(ly) * ny_
                    count_p += np_
                    count_y += ny_
                    if contact_head:
                        _, _, lc = masked_losses(batch_logits, batch_y, target_p[selected], target_y[selected],
                            p_mask[selected], y_mask[selected], outputs[2], target_c[selected], c_mask[selected])
                        nc_ = int(c_mask[selected].sum())
                        total_c += float(lc) * nc_
                        count_c += nc_
                        probabilities.append(torch.sigmoid(outputs[2]).numpy())
                    logits.append(batch_logits.numpy())
                    predictions.append(batch_y.numpy() * y_scale + y_mean)
            weighted_loss = (options["position_loss_weight"] * total_p / max(count_p, 1)
                             + options["wrench_loss_weight"] * total_y / max(count_y, 1)
                             + CONTACT_DEFINITION["loss_weight"] * total_c / max(count_c, 1))
            return (weighted_loss, (np.concatenate(logits) if logits else np.empty((0, 25))),
                    (np.concatenate(predictions) if predictions else np.empty((0, 6))),
                    np.concatenate(probabilities) if probabilities else None)

        comparison = None
        if parent:
            old_validation = set(parent["validation_trial_ids"])
            fixed_indices = np.asarray([index for index in validation_indices
                                        if data["windows"][index]["trial_id"] in old_validation], dtype=np.int64)
            if {data["windows"][index]["trial_id"] for index in fixed_indices} != old_validation:
                raise ValueError("父模型固定验证试次缺少原始窗口，不能建立可比较结果")
            identities = [{key: data["windows"][index][key] for key in
                           ("trial_id", "baseline_id", "reference_id", "stream_epoch", "frame_ids", "stamp")}
                          for index in fixed_indices]
            parent_eval = evaluate(fixed_indices) if len(fixed_indices) else None
            comparison = {"schema": "spectral_parent_child_validation_v1", "available": bool(len(fixed_indices)),
                          "reason": None if len(fixed_indices) else "父模型没有独立验证试次，无法比较父子验证结果",
                          "validation_trial_ids": sorted(old_validation), "window_count": len(fixed_indices),
                          "subset_count": len(fixed_indices),
                          "window_identity_sha256": canonical_digest(identities) if identities else None,
                          "parent": _metrics(data, fixed_indices, *parent_eval[1:]) if parent_eval else None,
                          "child": None, "normalization_inherited": True, "checkpoint_resume": False}

        last_update = 0.
        for epoch in range(1, options["epochs"] + 1):
            control.checkpoint()
            network.train()
            total = 0.
            for batch_index, (selected,) in enumerate(loader):
                control.checkpoint()  # Pause acknowledgment is issued outside each completed batch.
                optimizer.zero_grad(set_to_none=True)
                outputs = network(x[selected])
                logits, predicted = outputs[:2]
                lp, ly = masked_losses(logits, predicted, target_p[selected], target_y[selected], p_mask[selected], y_mask[selected])
                loss = options["position_loss_weight"] * lp + options["wrench_loss_weight"] * ly
                if contact_head:
                    _, _, lc = masked_losses(logits, predicted, target_p[selected], target_y[selected],
                        p_mask[selected], y_mask[selected], outputs[2], target_c[selected], c_mask[selected])
                    loss = loss + CONTACT_DEFINITION["loss_weight"] * lc
                if not torch.isfinite(loss).item():
                    raise ValueError("全谱训练损失出现非有限数值")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(network.parameters(), 5.)
                optimizer.step()
                total += float(loss.detach()) * len(selected)
                if time.monotonic() - last_update >= .15:
                    last_update = time.monotonic()
                    events.put({"status": "running", "stage": "training", "epoch": epoch,
                                "batch": batch_index + 1, "batch_count": len(loader), "epochs": options["epochs"],
                                "progress_percent": min(94., 15. + 79. * ((epoch - 1) + (batch_index + 1) / len(loader)) / options["epochs"]),
                                "train_loss": total / max(1, (batch_index + 1) * options["batch_size"])})
            control.checkpoint()
            train_loss = total / len(train_indices)
            validation_loss = evaluate(validation_indices)[0] if len(validation_indices) else None
            history.append({"epoch": epoch, "train_loss": train_loss, "validation_loss": validation_loss})
            if validation_loss is not None:
                if validation_loss < best_loss - 1e-7:
                    best_loss, best_epoch, wait = validation_loss, epoch, 0
                    best_state = {key: value.detach().clone() for key, value in network.state_dict().items()}
                else:
                    wait += 1
                if wait >= options["patience"]:
                    break
        if best_state is not None:
            network.load_state_dict(best_state)
        control.checkpoint()
        train_eval = evaluate(train_indices)
        val_eval = evaluate(validation_indices) if len(validation_indices) else None
        if comparison and comparison["available"]:
            child_eval = evaluate(fixed_indices)
            comparison["child"] = _metrics(data, fixed_indices, *child_eval[1:])
        trained_points = sorted({f"P{position + 1:02d}" for position in data["position"][train_indices][data["position_mask"][train_indices]]})
        evaluation = {"schema": "spectral_evaluation_v1", "independent_validation": bool(len(validation_indices)),
                      "validation_note": "完整会话隔离" if len(validation_indices) and data["split"]["group_mode"] == "session" else
                                         "完整试次与共享无载来源隔离" if len(validation_indices) else "数据不足，无独立验证；训练指标不能代表独立准确率",
                       "train": _metrics(data, train_indices, *train_eval[1:]),
                       "validation": _metrics(data, validation_indices, *val_eval[1:]) if val_eval else None,
                      "trained_point_ids": trained_points, "best_epoch": best_epoch, "history": history,
                      "split_group_mode": data["split"]["group_mode"], "rejected": data["rejected"],
                      "training_sampling": sampling,
                      "train_distribution": "selected_for_optimization", "validation_distribution": "complete_natural_distribution",
                      "hardware_accuracy_qualified": False, "c_batch_used": False,
                      **status_fields(plan), "finetuning_comparison": comparison}
        lineage = {"schema": "spectral_weights_lineage_v1", **status_fields(plan), "weights_only": True,
                   "checkpoint_resume": False, "normalization_source": "parent_model" if parent else "train_split",
                   "normalization_parent_sha256": plan["parent_model_sha256"]}
        drift = data.get("input_kind") == "delta_lambda_9"
        metadata = {"wavelength_nm": data["wavelength_nm"], "preprocessing": data["preprocessing"],
                    "sample_rate_hz": data["sample_rate_hz"], "trained_point_ids": trained_points,
                    "input_normalization": input_normalization, "output_normalization": output_normalization,
                    "acquisition_provenance": data["acquisition_provenance"], "split": data["split"],
                    "evaluation": evaluation, "references": data["references"], "sync_rule": data["sync_rule"],
                    "training_options": options, "source_window_count": len(data["windows"]),
                    **status_fields(plan), "training_lineage": lineage,
                    "training_sampling": sampling,
                    "training_trial_ids": sorted({data["windows"][index]["trial_id"] for index in train_indices}),
                    "validation_trial_ids": sorted({data["windows"][index]["trial_id"] for index in validation_indices}),
                    "window_rule": {"version": "nine_fbg_causal_windows_v1" if drift else "spectral_causal_windows_v1", "length": 16,
                                    "max_gap_ms": options["max_spectrum_gap_ms"], "target": "last_frame", "hidden_init": "zero"}}
        if contact_head:
            metadata["contact_definition"] = dict(CONTACT_DEFINITION)
            metadata["contact_label_rule"] = deepcopy(data["contact_label_rule"])
        if drift:
            metadata.update(input_kind="delta_lambda_9", method="drift_gru", input_units="pm",
                            fbg_ids=data["fbg_ids"], peak_definition=data["peak_definition"])
        control.checkpoint()
        verify_plan(userdata, plan, checkpoint=control.checkpoint, verify_raw=True)
        method = options["method"]
        model_id = ("X" if method == TIMEXER_METHOD else "T" if method == TSMIXER_METHOD else "S") + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid.uuid4().hex[:8]
        events.put({"stage": "saving", "progress_percent": 97, "message": "正在校验并原子保存候选模型"})
        saved = save_bundle(userdata, model_id, network, metadata)
        # A cancellation arriving during atomic save is honored; a complete candidate is retained as evidence.
        control.checkpoint()
        events.put({"status": "completed", "stage": "completed", "progress_percent": 100,
                    "model_id": model_id, "point_ids": trained_points, "report": evaluation,
                    "created_utc": saved["created_utc"], "message": "候选模型已完整保存，可在无接触间隙手动应用"})
    except _Cancelled:
        events.put({"status": "cancelled", "stage": "cancelled", "message": "训练已取消，进程已停止"})
    except Exception as exc:
        label = (FORECAST_LABELS[options["method"]] + "训练失败：" if options.get("method") in FORECAST_METHODS else
                 "九路漂移训练失败：" if options.get("method") == "drift_gru" else "全谱训练失败：")
        events.put({"status": "failed", "stage": "failed", "error": str(exc), "message": label + str(exc)})
    finally:
        events.close()
        events.join_thread()


class SpectralTrainingManager:
    """One worker slot, with pause reasons owned independently by user/acquisition."""
    def __init__(self, userdata):
        self.userdata = Path(userdata)
        self.lock = threading.RLock()
        self.process = self.commands = self.events = self.monitor = None
        self.pause_reasons = set()
        self._closed = False
        self._status_revision = 0
        self._state = {"status": "idle", "stage": "idle", "method": "spectral_gru", "method_label": METHOD_LABEL,
                       "job_id": None, "model_id": None, "session_ids": [], "point_ids": [], "progress_percent": 0,
                       "training_mode": "scratch", "base_model_id": None, "parent_model_sha256": None,
                       "selected_session_ids": [], "new_session_ids": [], "merged_session_ids": [],
                       "error": None, "report": None, "pause_reasons": [], "busy": False, "active": False, "running": False}

    @property
    def active(self):
        with self.lock:
            return self._state["status"] in ACTIVE

    def status(self):
        with self.lock:
            value = deepcopy(self._state)
            # A terminal event can arrive before its process/queues have been
            # reaped. Keep the slot busy until the watcher releases it so an
            # immediate next generation cannot race process cleanup.
            value["busy"] = value["active"] = value["running"] = value["status"] in ACTIVE or self.process is not None
            value["progress_pct"] = value["progress_percent"]
            value["pause_reasons"] = sorted(self.pause_reasons) if value["active"] else []
            return value

    def status_if_changed(self, revision):
        """Avoid copying a completed evaluation on every acquisition tick."""
        with self.lock:
            if revision == self._status_revision:
                return self._status_revision, None
            return self._status_revision, self.status()

    def start(self, session_ids, options=None):
        explicit_options = dict(options or {})
        options = checked_options(options)
        if options["method"] in FORECAST_METHODS:
            return self._start_forecaster(session_ids, options)
        from .spectral_finetuning import prepare_training, status_fields
        session_ids, plan = prepare_training(self.userdata, session_ids, options, explicit_options=explicit_options)
        with self.lock:
            if self._closed:
                raise ValueError("训练管理器已关闭")
            if self.active or self.process is not None:
                raise ValueError("已有训练任务，暂停中的任务仍占用训练名额")
            self.pause_reasons.clear()
            self._status_revision += 1
            job_id = "spectral_" + uuid.uuid4().hex[:16]
            self._state.update(status="running", stage="starting", job_id=job_id, model_id=None,
                               method=options["method"],
                               method_label=(DRIFT_METHOD_LABEL if options["method"] == "drift_gru" else
                                             FORECAST_LABELS.get(options["method"], METHOD_LABEL)),
                               session_ids=list(session_ids), point_ids=[], progress_percent=0, error=None, report=None,
                               options=deepcopy(options), created_utc=datetime.now(timezone.utc).isoformat(),
                               **status_fields(plan),
                               message="正在启动独立 CPU 训练进程")
            context = multiprocessing.get_context("spawn")
            self.commands, self.events = context.Queue(), context.Queue()
            self.process = context.Process(target=_worker, args=(str(self.userdata), job_id, session_ids, options,
                                                                self.commands, self.events, plan), name="9FBG-spectral-training", daemon=True)
            try:
                self.process.start()
            except Exception:
                self.commands.close()
                self.events.close()
                self.process = self.commands = self.events = None
                self._state.update(status="failed", stage="failed", error="无法启动训练子进程")
                self._status_revision += 1
                raise
            self._state["worker_pid"] = self.process.pid
            self.monitor = threading.Thread(target=self._watch, name="9FBG-spectral-training-monitor", daemon=True)
            self.monitor.start()
            return self.status()

    def _start_forecaster(self, session_ids, options):
        from .spectral_finetuning import _source
        from .history import _ids
        session_ids = _ids(session_ids)
        if len(session_ids) > 100:
            raise ValueError("预测模型一次最多选择 100 个 A/B 会话")
        sources = [_source(self.userdata, sid) for sid in session_ids]
        # _source verifies that each closed manifest is a complete A/B session.
        with self.lock:
            if self._closed or self.active or self.process is not None:
                raise ValueError("已有训练任务或训练管理器已关闭")
            self.pause_reasons.clear()
            self._status_revision += 1
            method = options["method"]
            label = FORECAST_LABELS[method]
            job_id = method + "_" + uuid.uuid4().hex[:16]
            self._state.update(status="running", stage="starting", job_id=job_id, model_id=None, method=method,
                               method_label=label, session_ids=list(session_ids), point_ids=[],
                               progress_percent=0, error=None, report=None, options=deepcopy(options),
                               training_mode="scratch", base_model_id=None, created_utc=datetime.now(timezone.utc).isoformat(),
                               message="正在启动" + label + "训练进程")
            context = multiprocessing.get_context("spawn")
            self.commands, self.events = context.Queue(), context.Queue()
            self.process = context.Process(target=_forecast_entry, args=(str(self.userdata), job_id, session_ids, options,
                                                                          self.commands, self.events),
                                           name="9FBG-forecast-training", daemon=True)
            try:
                self.process.start()
            except Exception:
                self.commands.close(); self.events.close()
                self.commands = self.events = self.process = None
                self._state.update(status="failed", stage="failed", error="无法启动预测训练子进程")
                self._status_revision += 1
                raise
            self._state["worker_pid"] = self.process.pid
            self.monitor = threading.Thread(target=self._watch, name="9FBG-forecast-monitor", daemon=True)
            self.monitor.start()
            return self.status()

    def _watch(self):
        with self.lock:
            process, events, commands = self.process, self.events, self.commands
        try:
            while True:
                try:
                    event = events.get(timeout=.1)
                except queue.Empty:
                    if process.is_alive():
                        continue
                    break
                with self.lock:
                    status = event.get("status")
                    # A stale running update cannot undo a more recent request.
                    if self._state["status"] == "cancelling" and status in {"running", "paused"}:
                        event.pop("status", None)
                    elif self.pause_reasons and status == "running":
                        event["status"] = "pause_requested"
                    elif not self.pause_reasons and status == "paused":
                        event.pop("status", None)
                    self._state.update(event)
                    self._status_revision += 1
                    if self._state["status"] != "completed":
                        self._state["progress_percent"] = min(99, self._state["progress_percent"])
            process.join(timeout=2)
            with self.lock:
                if self._state["status"] in ACTIVE:
                    self._state.update(status="cancelled" if self._state["status"] == "cancelling" else "failed",
                                       stage="stopped", error=None if self._state["status"] == "cancelling" else
                                       "训练进程提前退出（退出码 " + str(process.exitcode) + "）")
                    self._status_revision += 1
        except (EOFError, OSError, ValueError) as exc:
            with self.lock:
                if self._state["status"] in ACTIVE:
                    self._state.update(status="failed", stage="failed", error="训练进程通信结束：" + str(exc))
                    self._status_revision += 1
        finally:
            if not process.is_alive():
                process.close()
            for channel in (commands, events):
                try:
                    channel.close()
                    channel.cancel_join_thread()
                except (OSError, ValueError):
                    pass
            with self.lock:
                if self.process is process:
                    self.process = self.commands = self.events = None
                    self._status_revision += 1


    def pause(self, reason="user"):
        if reason not in {"user", "acquisition"}:
            raise ValueError("未知训练暂停原因")
        with self.lock:
            if self.active and self._state["status"] != "cancelling":
                self.pause_reasons.add(reason)
                self._status_revision += 1
                self.commands.put({"action": "pause_reasons", "reasons": sorted(self.pause_reasons)})
                if self._state["status"] != "paused":
                    self._state.update(status="pause_requested", message="等待当前批次结束后暂停")
            return self.status()

    def resume(self, reason="user"):
        if reason not in {"user", "acquisition"}:
            raise ValueError("未知训练暂停原因")
        with self.lock:
            self._status_revision += 1
            self.pause_reasons.discard(reason)
            if self.active and self._state["status"] != "cancelling":
                self.commands.put({"action": "pause_reasons", "reasons": sorted(self.pause_reasons)})
                if not self.pause_reasons:
                    self._state.update(status="running", message="正在继续训练")
            return self.status()

    def cancel(self):
        with self.lock:
            if self.active and self._state["status"] != "cancelling":
                self._state.update(status="cancelling", message="正在取消并回收训练进程")
                self._status_revision += 1
                self.commands.put({"action": "cancel"})
            return self.status()

    def close(self):
        with self.lock:
            self._closed = True
            self.cancel()
            process, monitor = self.process, self.monitor
        if monitor and monitor is not threading.current_thread():
            monitor.join(timeout=3)
        if process:
            try:
                if process.is_alive():
                    process.terminate()
                    process.join(timeout=2)
                if monitor and monitor.is_alive():
                    monitor.join(timeout=2)
            except ValueError:  # Monitor already reaped and closed it.
                pass
        return self.status()
