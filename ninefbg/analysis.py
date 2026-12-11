"""Offline experiment tables/models and FBG-only live research predictions."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import threading
import time
import uuid

from .storage import clean
from .capture_setup import setup_allows_trial
from .tracking import ALGORITHM_VERSION


_METHOD_LABELS = {"linear": "加权最小二乘", "mlp": "小型 MLP", "spectral_gru": "全谱 MLP＋GRU（六维力）", "drift_gru": "寻峰漂移 MLP＋GRU（六维力）", "timexer_forecast": "TimeXer（六轴力预测实验）", "tsmixer_forecast": "TSMixer（六轴力预测实验）"}


def _repair_tsmixer_point_coverage(metadata):
    point_definition = metadata.get("point_recognition")
    expected_labels = [f"P{index:02d}" for index in range(1, 26)] + ["NO_CONTACT"]
    if (not isinstance(point_definition, dict) or point_definition.get("class_count") != 26
            or point_definition.get("label_order") != expected_labels):
        return False
    train_metrics = ((metadata.get("evaluation") or {}).get("train") or {}).get("point_recognition")
    matrix = train_metrics.get("confusion_matrix") if isinstance(train_metrics, dict) else None
    if (not isinstance(matrix, list) or len(matrix) != 26
            or any(not isinstance(row, list) or len(row) != 26
                   or any(type(count) is not int or count < 0 for count in row) for row in matrix)):
        return False
    untrained = [label for label, row in zip(expected_labels, matrix) if sum(row) == 0]
    point_definition["untrained_classes"] = untrained
    for split_name in ("train", "validation"):
        split = (metadata.get("evaluation") or {}).get(split_name) or {}
        point_metrics = split.get("point_recognition") if isinstance(split, dict) else None
        if isinstance(point_metrics, dict):
            point_metrics["untrained_classes"] = list(untrained)
    return True


def _id(value):
    if not isinstance(value, str) or not value or len(value) > 100 or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in value):
        raise ValueError("记录标识格式无效")
    return value


def _digest_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _training_source_paths(userdata, session_ids):
    """A physical archive is one source, even if a lookup returns aliases."""
    from .history import session_path
    paths, seen = [], set()
    for session_id in session_ids:
        _id(session_id)
        path = Path(session_path(userdata, session_id, include_deleted=False)).resolve()
        identity = os.path.normcase(str(path))
        if identity in seen:
            raise ValueError("所选记录指向同一原始会话，不能重复计入训练或分析")
        seen.add(identity)
        paths.append(path)
    for session_id, path in zip(session_ids, paths):
        if path.name != session_id:
            raise ValueError("采集数据标识大小写与保存目录不一致，请刷新列表")
    return paths


def _physical_definition(settings):
    """Keep absent historical coordinate semantics absent, rather than migrate them."""
    definition = {key: deepcopy(settings.get(key)) for key in ("finger_id", "point_grid", "force_sign")}
    if "coordinate_definition" in settings:
        definition["coordinate_definition"] = deepcopy(settings["coordinate_definition"])
    return definition


def _training_conditions(settings):
    """Compare declared collection conditions without migrating old definitions."""
    conditions = settings.get("conditions") or {}
    if not isinstance(conditions, dict):
        raise ValueError("会话装夹与环境条件格式无效")

    def normalize(key, value):
        if value is None or isinstance(value, str) and not value.strip():
            return None
        if key == "fixation":
            if not isinstance(value, str):
                raise ValueError("会话装夹方式必须为文本")
            return value.strip()
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError("会话温度必须为有限数值或留空")
        return float(value)

    result = {}
    for key in ("fixation", "temperature_C"):
        nested = normalize(key, conditions.get(key))
        historical = normalize(key, settings.get(key))
        if key in conditions and key in settings and nested != historical:
            raise ValueError("会话装夹或温度元数据存在冲突")
        result[key] = nested if key in conditions else historical
    return result


def _incompatible_sources(reason, session_id, settings, first_id, first_settings):
    def label(value, metadata):
        data_id = metadata.get("data_id")
        return value + ("（数据编号 " + data_id + "）" if isinstance(data_id, str) and data_id.strip() else "")
    return ValueError(reason + "；不兼容记录：" + label(session_id, settings) +
                      "；与首条记录 " + label(first_id, first_settings) + " 不同，请分开训练")


def _archived_source_path(userdata, session_id):
    from .history import session_path
    try:
        return session_path(userdata, session_id, include_deleted=True)
    except ValueError as exc:
        # Preserve the existing portable-model behavior only for absent data;
        # ambiguous directories or unsafe paths must still reject the model.
        if str(exc) != "采集数据不存在或已删除":
            raise
        return None


def _model_time(value):
    if not isinstance(value, str) or not value:
        return None
    try:
        stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return stamp if stamp.tzinfo else stamp.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _model_sources(userdata, bundle):
    """Read explicit source metadata; never derive data IDs/dates from filenames."""
    sources = (bundle.get("acquisition_provenance") or {}).get("sources", [])
    result = []
    for source in sources if isinstance(sources, list) else []:
        if not isinstance(source, dict) or not isinstance(source.get("session_id"), str):
            continue
        record = {"session_id": source["session_id"], "data_id": source.get("data_id"),
                  "started_utc": source.get("started_utc"), "ended_utc": source.get("ended_utc"),
                  "manifest_sha256": source.get("manifest_sha256"), "manifest_verified": False}
        try:
            directory = _archived_source_path(userdata, _id(source["session_id"]))
            path = directory / "manifest.json" if directory is not None else None
            if path is not None and path.is_file() and _digest_file(path) == source.get("manifest_sha256"):
                manifest = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(manifest, dict) and isinstance(manifest.get("settings"), dict):
                    record.update(data_id=manifest["settings"].get("data_id"),
                                  started_utc=manifest.get("started_utc"), ended_utc=manifest.get("ended_utc"),
                                  manifest_verified=True)
        except (ValueError, OSError, TypeError):
            pass
        for key in ("data_id", "started_utc", "ended_utc"):
            if not isinstance(record[key], str):
                record[key] = None
        for key in ("started", "ended"):
            stamp = _model_time(record[key + "_utc"])
            record[key + "_minute"] = stamp.isoformat(timespec="minutes") if stamp else None
        result.append(record)
    return result


def _validate_live_pilot(bundle, userdata):
    """Check an archived research model without refitting or changing references."""
    from .pilot import validate_pilot_model
    validate_pilot_model(bundle)
    if bundle.get("algorithm_version") != ALGORITHM_VERSION or bundle.get("source_kind") != "hardware":
        raise ValueError("研究模型必须来自真实硬件，且提峰算法须与当前固定算法一致")
    if bundle.get("scope") not in {"measured_points_same_session_research_only", "measured_points_multi_session_research_only"}:
        raise ValueError("研究模型适用范围定义不兼容")
    provenance = bundle.get("acquisition_provenance")
    physical = provenance.get("physical_definition") if isinstance(provenance, dict) else None
    if not isinstance(physical, dict) or not isinstance(physical.get("finger_id"), str) or not physical["finger_id"].strip() or type(physical.get("force_sign")) not in (int, float) or physical["force_sign"] not in (-1, 1):
        raise ValueError("研究模型缺少有效的触觉件或法向力物理定义")
    grid = physical.get("point_grid")
    point_ids = {f"P{i:02d}" for i in range(1, 26)}
    if not isinstance(grid, list) or len(grid) != 25 or any(not isinstance(point, dict) or not isinstance(point.get("id"), str) for point in grid) or {point["id"] for point in grid} != point_ids:
        raise ValueError("研究模型缺少完整的点位坐标定义")
    for point in grid:
        if any(type(point.get(key)) not in (int, float) or not math.isfinite(point[key]) for key in ("row", "col", "x_norm", "y_norm")):
            raise ValueError("研究模型点位坐标不是有限数值")
    if "coordinate_definition" in physical and (not isinstance(physical["coordinate_definition"], dict) or not isinstance(physical["coordinate_definition"].get("schema"), str) or not physical["coordinate_definition"]["schema"]):
        raise ValueError("研究模型的坐标约定版本无效")
    sources = provenance.get("sources")
    if not isinstance(sources, list) or not 1 <= len(sources) <= 100 or any(not isinstance(source, dict) for source in sources):
        raise ValueError("研究模型缺少完整的原始数据来源")
    source_ids = [_id(source.get("session_id")) for source in sources]
    if len(set(source_ids)) != len(source_ids):
        raise ValueError("研究模型原始数据来源重复")
    expected_scope = "measured_points_multi_session_research_only" if len(sources) > 1 else "measured_points_same_session_research_only"
    if bundle["scope"] != expected_scope:
        raise ValueError("研究模型适用范围与原始会话数量不一致")
    def sha256(value):
        return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdefABCDEF" for c in value)
    required = {"raw_spectra.jsonl", "raw_force.jsonl", "results.jsonl", "events.jsonl"}
    training_provenance = bundle.get("provenance")
    training_ids = training_provenance.get("training_session_ids") if isinstance(training_provenance, dict) else None
    if not isinstance(training_ids, list) or any(not isinstance(value, str) for value in training_ids) or sorted(training_ids) != sorted(source_ids):
        raise ValueError("研究模型训练会话与原始来源不一致")
    conditions = provenance.get("training_conditions")
    if conditions is not None and (not isinstance(conditions, dict) or conditions != _training_conditions(conditions)):
        raise ValueError("研究模型装夹与环境条件定义无效")
    if len(sources) > 1 and conditions is None:
        raise ValueError("多会话研究模型缺少装夹与环境相容性记录")
    for source, session_id in zip(sources, source_ids):
        files = source.get("files")
        if not sha256(source.get("manifest_sha256")) or not isinstance(files, dict) or set(files) != required or not all(sha256(value) for value in files.values()):
            raise ValueError("研究模型缺少原始四文件与清单的来源校验摘要")
        if conditions is not None and source.get("training_conditions") != conditions:
            raise ValueError("研究模型各来源的装夹或环境条件不一致")
        directory = _archived_source_path(userdata, session_id)
        path = directory / "manifest.json" if directory is not None else None
        if path is not None:
            if not path.is_file() or _digest_file(path) != source["manifest_sha256"]:
                raise ValueError("研究模型原始会话清单哈希不匹配")
            manifest = json.loads(path.read_text(encoding="utf-8"))
            settings = manifest.get("settings") if isinstance(manifest, dict) else None
            if not isinstance(settings, dict) or manifest.get("kind") != "9fbg_calibration_experiment_v1" or manifest.get("complete") is not True or _physical_definition(settings) != physical or manifest.get("files") != files:
                raise ValueError("研究模型与完整原始会话的物理定义或来源不一致")
            if conditions is not None and _training_conditions(settings) != conditions:
                raise ValueError("研究模型与原始会话的装夹或环境条件不一致")
    return True


def load_rows(userdata, session_ids, progress=None):
    """Verify immutable raw evidence and exclude aborted/marked entire trials."""
    from .experiment import get_session
    from .reprocess import reprocess_session
    if not isinstance(session_ids, list) or not session_ids or len(session_ids) > 100 or any(not isinstance(value, str) for value in session_ids) or len(set(session_ids)) != len(session_ids):
        raise ValueError("请选择不重复的已结束实验会话，最多 100 个")
    paths = _training_source_paths(userdata, session_ids)
    rows, sources, omitted, physical, training_conditions = [], [], {}, None, None
    first_settings = None
    for session_index, (session_id, path) in enumerate(zip(session_ids, paths), 1):
        manifest = get_session(userdata, session_id)
        if manifest.get("kind") != "9fbg_calibration_experiment_v1" or manifest.get("complete") is not True:
            raise ValueError("实验记录未完整结束，不能用于拟合：" + session_id)
        settings = manifest["settings"]
        if settings.get("acquisition_protocol") in {"timed_wrench_v1", "force_target_wrench_v1"}:
            raise ValueError("六维全谱会话只用于 spectral_gru，不能进入旧九峰训练或补算")
        signature = _physical_definition(settings)
        if physical is None:
            physical = signature
            first_settings = settings
        elif signature != physical:
            raise _incompatible_sources("不能混合不同触觉件、点位坐标或法向力定义的会话", session_id, settings, session_ids[0], first_settings)
        conditions = _training_conditions(settings)
        if training_conditions is None:
            training_conditions = conditions
        elif conditions != training_conditions:
            raise _incompatible_sources("不能混合不同装夹方式或温度环境条件的会话；留空须与留空一致", session_id, settings, session_ids[0], first_settings)
        if not setup_allows_trial(settings):
            raise ValueError("会话缺少法向力方向或点位确认")
        def notify(value):
            if progress:
                progress({"session_id": session_id, "session_index": session_index,
                          "session_count": len(session_ids), **value})
        notify({"stage": "校验会话原始来源", "source_progress_percent": 0})
        files = manifest.get("files", {})
        if not {"raw_spectra.jsonl", "raw_force.jsonl", "results.jsonl", "events.jsonl"}.issubset(files):
            raise ValueError("实验缺少原始两路、逐峰结果或操作事件")
        for file_index, (name, expected) in enumerate(files.items(), 1):
            if name not in {"raw_spectra.jsonl", "raw_force.jsonl", "results.jsonl", "events.jsonl"} or _digest_file(path / name) != expected:
                raise ValueError("实验来源文件哈希不匹配：" + session_id + "/" + name)
            notify({"stage": "校验原始文件", "file": name,
                    "verified_files": file_index, "total_files": len(files)})
        trials = {trial["trial_id"]: trial for trial in manifest.get("final", {}).get("trials", [])}
        accepted = 0
        extracted = reprocess_session(path, manifest, progress=notify)
        notify({"stage": "本会话原始光谱补算完成", "source_progress_percent": 100})
        for row in extracted:
            trial = trials.get(row.get("trial_id"))
            reason = None
            if not row.get("valid") or row.get("bad") or row.get("manual_mark"):
                reason = "质量无效或人工异常"
            elif trial and (trial.get("status") != "completed" or trial.get("bad") or trial.get("manual_mark")):
                reason = "整次按压未完成或已标记异常"
            elif trial and settings.get("guided_acquisition") is True and (
                    not isinstance(trial.get("quality"), dict) or trial["quality"].get("accepted") is not True
                    or trial["quality"].get("criteria_version") != "guided_round_v1"):
                reason = "引导采集轮次缺少通过的完整质量检查"
            elif row.get("phase") not in {"unloaded", "preload", "loading", "hold"}:
                reason = "释放或恢复阶段仅保留原始记录"
            elif row.get("lateral_warning"):
                reason = "侧向分量超过初始检查比例"
            elif row.get("phase") in {"preload", "loading", "hold"} and not trial:
                reason = "缺少完整独立按压身份"
            elif row.get("phase") == "preload":
                force, threshold = row.get("force_N"), row.get("force_noise_threshold_N")
                threshold = max(0.05, threshold) if type(threshold) in (int, float) and math.isfinite(threshold) else 0.05
                if type(force) not in (int, float) or not math.isfinite(force) or abs(force) > threshold:
                    reason = "预采样力超过无载噪声范围，不作为无接触样本"
            elif row.get("phase") in {"loading", "hold"} and (type(row.get("force_N")) not in (int, float) or row["force_N"] <= row.get("force_noise_threshold_N", 0.05)):
                reason = "力接近空载噪声，不赋点位类别"
            if reason:
                omitted[reason] = omitted.get(reason, 0) + 1
                continue
            if row.get("phase") == "preload":
                row.update(recorded_phase="preload", phase="unloaded", point_id=None)
            # Baseline-only observations form a distinct group; no point label.
            if row.get("phase") == "unloaded":
                row["point_id"] = None
                row["trial_id"] = row.get("trial_id") or "baseline_" + str(row.get("baseline_id"))
            row["source_trial_id"] = row["trial_id"]
            row["trial_id"] = session_id + ":" + row["trial_id"]
            row["baseline_id"] = session_id + ":" + str(row["baseline_id"])
            row.update(session_id=session_id, split=settings["batch"], finger_id=settings["finger_id"])
            rows.append(row)
            accepted += 1
        sources.append({"session_id": session_id, "manifest_sha256": _digest_file(path / "manifest.json"),
                        "files": files, "accepted_rows": accepted, "raw_spectra": manifest.get("counts", {}).get("raw_spectra", 0),
                        "online_processed_rows": manifest.get("counts", {}).get("results", 0),
                        "offline_processed_rows": len(extracted), "feature_processing": "frozen_identity_raw_replay_v1",
                        "training_conditions": deepcopy(conditions)})
    if not rows:
        raise ValueError("所选会话没有通过基线、同步、九峰及完整试次检查的样本")
    return rows, {"sources": sources, "omitted": omitted, "physical_definition": physical,
                  "training_conditions": training_conditions,
                  "feature_coverage_note": "离线逐个补算原始光谱，沿用保存的固定身份窗口、算法配置和本次基线；原始与在线结果均不覆盖。仅质量有效且完整试次帧进入训练表。"}


def _validate_spectral_sources(userdata, bundle):
    from .peak_drift_data import is_compact, RECORDING_SCHEMA
    for source in bundle["acquisition_provenance"]["sources"]:
        directory = _archived_source_path(userdata, _id(source["session_id"]))
        if directory is None:
            continue
        path = directory / "manifest.json"
        if not path.is_file() or _digest_file(path) != source["manifest_sha256"]:
            raise ValueError("全谱模型来源清单哈希不匹配")
        manifest = json.loads(path.read_text(encoding="utf-8-sig"))
        compact = is_compact(manifest)
        if (manifest.get("kind") != "9fbg_calibration_experiment_v1" or manifest.get("complete") is not True or
                (source.get("recording_schema") == RECORDING_SCHEMA) != compact or
                any(manifest.get("files", {}).get(name) != digest for name, digest in source["files"].items())):
            raise ValueError("全谱模型来源不是对应的完整会话")


class AnalysisController:
    def __init__(self, userdata):
        self.userdata = Path(userdata)
        self.lock = threading.RLock()
        self.busy, self.error, self.report = False, None, None
        self.job_id = self.report_id = self.model_id = None
        self.bundle = None
        self.forecast_model = None
        self._forecast_predictor = None
        self._forecast_has_point_head = False
        self.forecast_metadata = None
        self.forecast_frames = []
        self.forecast_seen = set()
        self.forecast_epoch = None
        self.forecast_force_epoch = None
        self._forecast_force_frames = []
        self._forecast_history_frames = []
        self._forecast_pending_comparisons = []
        self._forecast_comparison = None
        self._forecast_paired_ids = set()
        self.forecast_reference = None
        self.forecast_reference_request = None
        self.forecast_reference_spectra = []
        self.forecast_reference_forces = []
        self.forecast_generation = 0
        self._forecast_pending_input = None
        self._forecast_worker_active = False
        self.forecast_prediction = {"schema": "timexer_forecast_prediction_v1", "status": "尚未载入", "valid": False}
        self.inference_active = False
        self._inference_stopped = False
        self._inference_generation = 0
        self.job_progress = {}
        self.training = {"job_id": None, "busy": False, "status": "idle", "progress_percent": 0,
                         "stage": "等待训练", "method": None, "method_label": None, "error": None,
                         "model_id": None, "point_ids": [], "session_ids": [], "created_utc": None,
                         "created_local_minute": None}
        self.truth_zero = {"ready": False, "count": 0, "reason": "尚未建立独立测试六轴零点"}
        self.test_reference = {"ready": False, "pending": False, "reason": "请确认当前无接触并建立独立测试光学参考"}
        self._zero_samples, self._zero_seen = [], set()
        from .spectral_runtime import SpectralRuntime
        self.spectral_runtime = SpectralRuntime()
        self.spectral_training = None
        self._spectral_starting = False
        self._training_snapshot_manager = None
        self._training_snapshot_revision = None

    def is_spectral(self):
        return bool(self.bundle and self.bundle.get("model_kind") == "spectral_gru")

    def is_timexer(self):
        return self.forecast_metadata is not None

    def _refresh_spectral_training(self):
        with self.lock:
            if self._spectral_starting:
                return
            manager = self.spectral_training
            if manager is None or self.training.get("method") not in {"spectral_gru", "drift_gru", "timexer_forecast", "tsmixer_forecast"}:
                return
            revision = self._training_snapshot_revision if self._training_snapshot_manager is manager else None
        # The manager can copy a large final evaluation. It must not hold the
        # analysis lock also used by the six-axis receiving thread.
        if hasattr(manager, "status_if_changed"):
            revision, status = manager.status_if_changed(revision)
            if status is None:
                return
        else:
            revision, status = None, manager.status()
        training, progress = deepcopy(status), deepcopy(status)
        with self.lock:
            if self._spectral_starting or self.spectral_training is not manager or self.training.get("method") not in {"spectral_gru", "drift_gru", "timexer_forecast", "tsmixer_forecast"}:
                return
            if (self._training_snapshot_manager is manager and revision is not None
                    and self._training_snapshot_revision is not None and revision < self._training_snapshot_revision):
                return
            self.training, self.job_progress = training, progress
            self.busy = bool(status.get("busy", status.get("active", False)))
            self.error = status.get("error")
            self._training_snapshot_manager, self._training_snapshot_revision = manager, revision

    def training_control(self, action, reason="user"):
        if isinstance(reason, str) and reason.startswith("acquisition:"):
            reason = "acquisition"
        if self.spectral_training is None or self.training.get("method") not in {"spectral_gru", "drift_gru", "timexer_forecast", "tsmixer_forecast"}:
            if reason == "acquisition":
                return deepcopy(self.training)
            raise ValueError("仅 MLP＋GRU 任务支持暂停、继续或取消")
        if action not in {"pause", "resume", "cancel"}:
            raise ValueError("未知训练控制操作")
        if action == "cancel":
            self.spectral_training.cancel()
        else:
            getattr(self.spectral_training, action)(reason)
        self._refresh_spectral_training()
        return deepcopy(self.training)

    def close(self):
        if self.spectral_training is not None:
            self.spectral_training.close()
        self.spectral_runtime.close()
        self._refresh_spectral_training()

    def on_spectrum(self, frame):
        self.spectral_runtime.submit(frame)
        self._forecast_submit_spectrum(frame)

    def on_force(self, frame):
        self._forecast_on_force(frame)
        with self.lock:
            zero = self.truth_zero
            if not zero.get("pending"):
                return
            stamp, epoch = frame.get("host_rx_monotonic_ns"), frame.get("stream_epoch")
            if epoch != zero.get("epoch"):
                zero.update(pending=False, ready=False, reason="PX6D 时段改变，请重新确认无载")
                return
            key = (epoch, frame.get("frame_id"))
            values = frame.get("force_values")
            if (frame.get("source_kind") != "hardware" or frame.get("time_quality") not in {"host_rx_approx", "hardware_mapped"}
                    or frame.get("valid") is False or frame.get("stale") is True or type(stamp) is not int
                    or stamp <= zero["requested_ns"] or key in self._zero_seen
                    or type(frame.get("frame_id")) not in (int, str) or not isinstance(values, list)
                    or len(values) != 6 or not all(type(x) in (int, float) and math.isfinite(x) for x in values)):
                return
            if self._zero_samples and stamp <= self._zero_samples[-1][0]:
                zero.update(pending=False, ready=False, reason="六轴时间回退，需重新确认无载")
                return
            if frame.get("axes") != ["Fx", "Fy", "Fz", "Mx", "My", "Mz"] or frame.get("units") != ["N", "N", "N", "N·m", "N·m", "N·m"]:
                return
            self._zero_seen.add(key)
            self._zero_samples.append((stamp, list(values), frame["frame_id"]))
            zero["count"] = min(12, len(self._zero_samples))
            if len(self._zero_samples) >= 12 and stamp - self._zero_samples[0][0] >= 400_000_000:
                sample = [self._zero_samples[round(i * (len(self._zero_samples)-1) / 11)] for i in range(12)]
                offsets = [statistics.median(row[1][axis] for row in sample) for axis in range(6)]
                zero.update(ready=True, pending=False, offsets=offsets,
                    noise_mad=[statistics.median(abs(row[1][axis] - offsets[axis]) for row in sample) for axis in range(6)],
                    source_frame_ids=[row[2] for row in sample], source_timestamps_ns=[row[0] for row in sample],
                    source_values=[deepcopy(row[1]) for row in sample], effective_ns=stamp,
                    trigger="operator_unloaded_confirmation", zero_id="Z" + uuid.uuid4().hex,
                    reason="六轴无载测试零点已建立")

    def _forecast_on_force(self, frame):
        should_predict = False
        with self.lock:
            if not self.inference_active or self.forecast_metadata is None:
                return
            stamp, epoch = frame.get("host_rx_monotonic_ns"), frame.get("stream_epoch")
            values = frame.get("force_values")
            if (frame.get("source_kind") != "hardware" or frame.get("time_quality") not in {"host_rx_approx", "hardware_mapped"}
                    or frame.get("valid") is False or frame.get("stale") is True or type(stamp) is not int
                    or not isinstance(values, list) or len(values) != 6
                    or frame.get("axes") != ["Fx", "Fy", "Fz", "Mx", "My", "Mz"]
                    or frame.get("units") != ["N", "N", "N", "N·m", "N·m", "N·m"]
                    or not all(type(value) in (int, float) and math.isfinite(value) for value in values)):
                return
            if self.forecast_force_epoch != epoch:
                self.forecast_force_epoch = epoch
                self._forecast_force_frames = []
                request = self.forecast_reference_request
                if request and request.get("force_epoch") != epoch:
                    self.forecast_reference_request = None
                    self.forecast_reference_forces = []
                self.forecast_reference = None
                self._reset_forecast_history("PX6D 采集时段改变，请重新确认无接触参考")
            if self._forecast_force_frames:
                gap = stamp - self._forecast_force_frames[-1]["stamp"]
                if gap <= 0:
                    self._forecast_force_frames = []
                    self.forecast_reference = None
                    self._reset_forecast_history("PX6D 时间回退，重新建立无载参考")
                    return
                if gap > 60_000_000:
                    self._forecast_force_frames = []
                    self._reset_forecast_history("PX6D 源帧间断，重新预热")
            row = {"stamp": stamp, "epoch": epoch, "values": list(values), "frame_id": frame.get("frame_id")}
            request = self.forecast_reference_request
            if request and stamp >= request["requested_ns"] and epoch == request["force_epoch"]:
                if self.forecast_reference_forces:
                    gap = stamp - self.forecast_reference_forces[-1]["stamp"]
                    if gap <= 0 or gap > 60_000_000:
                        self.forecast_reference_forces = []
                        self._reset_forecast_history("PX6D 无载参考采样时间间断，请重新确认")
                        return
                self.forecast_reference_forces.append(row)
                self._try_finish_forecast_reference()
            elif self.forecast_reference and stamp >= self.forecast_reference["effective_ns"]:
                self._forecast_force_frames.append(row)
                self._forecast_force_frames = self._forecast_force_frames[-4096:]
                self._forecast_history_frames.append(row)
                self._forecast_history_frames = self._forecast_history_frames[-512:]
                self._forecast_match_force(row)
                should_predict = True
        if should_predict:
            self._forecast_try_predict()

    def _forecast_submit_spectrum(self, frame):
        should_predict = False
        with self.lock:
            metadata = self.forecast_metadata
            if not self.inference_active or metadata is None:
                return
            stamp, epoch = frame.get("host_rx_monotonic_ns"), frame.get("stream_epoch")
            identity = (epoch, frame.get("frame_id"))
            if (frame.get("source_kind") != "hardware" or frame.get("time_quality") not in {"host_rx_approx", "hardware_mapped"}
                    or frame.get("valid") is False or type(stamp) is not int or not epoch
                    or identity in self.forecast_seen or not isinstance(frame.get("intensity"), list)
                    or len(frame["intensity"]) != 512 or not all(type(x) in (int, float) and math.isfinite(x) for x in frame["intensity"])):
                return
            if self.forecast_epoch != epoch:
                self.forecast_epoch = epoch
                self.forecast_seen.clear()
                requested = self.forecast_reference_request
                if requested and requested.get("optical_epoch") != epoch:
                    self.forecast_reference_request = None
                    self.forecast_reference_spectra = []
                self.forecast_reference = None
                self._reset_forecast_history("光谱采集时段改变，请重新确认无接触参考")
            self.forecast_seen.add(identity)
            requested = self.forecast_reference_request
            if requested and stamp >= requested["requested_ns"] and epoch == requested["optical_epoch"]:
                if self.forecast_reference_spectra:
                    gap = stamp - self.forecast_reference_spectra[-1]["host_rx_monotonic_ns"]
                    max_gap = metadata["training_options"]["max_spectrum_gap_ms"] * 1e6
                    if gap <= 0 or gap > max_gap:
                        self.forecast_reference_spectra = []
                        self._reset_forecast_history("光谱无载参考采样间断，请重新确认")
                        return
                self.forecast_reference_spectra.append(deepcopy(frame))
                self._try_finish_forecast_reference()
                return
            reference = self.forecast_reference
            if reference is None or stamp < reference["effective_ns"]:
                return
            if frame.get("wavelength_nm") != reference["wavelength_nm"] or frame.get("preprocessing", {}) != reference["preprocessing"]:
                self.forecast_reference = None
                self._reset_forecast_history("波长轴或预处理配置改变，请重新建立无载参考")
                return
            if self.forecast_frames:
                gap = stamp - self.forecast_frames[-1]["stamp"]
                max_gap = metadata["training_options"]["max_spectrum_gap_ms"] * 1e6
                if gap <= 0:
                    self._reset_forecast_history("光谱时间回退，重新预热")
                    return
                if gap > max_gap:
                    self._reset_forecast_history("光谱源帧间断，重新预热")
            delta = [float(a) - b for a, b in zip(frame["intensity"], reference["S0"])]
            self.forecast_frames.append({"stamp": stamp, "epoch": epoch, "frame_id": frame.get("frame_id"), "delta": delta})
            self.forecast_frames = self.forecast_frames[-metadata["history_length"]:]
            should_predict = True
        if should_predict:
            self._forecast_try_predict()

    def _forecast_match_force(self, row):
        if not self._forecast_pending_comparisons or not self.forecast_reference:
            return
        pending = []
        for candidate in self._forecast_pending_comparisons:
            delta = row["stamp"] - candidate["target_ns"]
            if delta < -10_000_000:
                pending.append(candidate)
            elif abs(delta) <= 10_000_000:
                actual = [value - zero for value, zero in zip(row["values"], self.forecast_reference["force_zero"])]
                predicted = candidate["values"]
                self._forecast_comparison = {
                    "source_end_monotonic_ns": candidate["source_end_ns"],
                    "comparison_target_ns": candidate["target_ns"],
                    "comparison_force_frame_id": row["frame_id"],
                    "comparison_force_stamp_ns": row["stamp"],
                    "wrench_pred": predicted, "wrench_truth": actual,
                    "wrench_error": [estimate - measured for estimate, measured in zip(predicted, actual)],
                }
        self._forecast_pending_comparisons = pending

    def _try_finish_forecast_reference(self):
        request = self.forecast_reference_request
        if not request or len(self.forecast_reference_spectra) < 12 or len(self.forecast_reference_forces) < 12:
            return
        spectra = self.forecast_reference_spectra
        forces = self.forecast_reference_forces
        if (spectra[-1]["host_rx_monotonic_ns"] - spectra[0]["host_rx_monotonic_ns"] < 400_000_000
                or forces[-1]["stamp"] - forces[0]["stamp"] < 400_000_000):
            return
        import numpy as np
        selected_spectra = [spectra[round(i * (len(spectra)-1) / 11)] for i in range(12)]
        selected_forces = [forces[round(i * (len(forces)-1) / 11)] for i in range(12)]
        axis = selected_spectra[0].get("wavelength_nm")
        preprocessing = selected_spectra[0].get("preprocessing", {})
        if any(row.get("wavelength_nm") != axis or row.get("preprocessing", {}) != preprocessing for row in selected_spectra):
            self.forecast_reference_request = None
            self.forecast_prediction = {"schema": "timexer_forecast_prediction_v1", "status": "参考失败", "valid": False,
                                        "reason": "无载参考期间波长轴或预处理配置改变"}
            return
        offsets = np.median(np.asarray([row["force_values"] if "force_values" in row else row["values"] for row in selected_forces], dtype=np.float64), axis=0)
        self.forecast_reference = {"schema": "timexer_live_reference_v1", "S0": np.median(np.asarray([row["intensity"] for row in selected_spectra], dtype=np.float64), axis=0).tolist(),
                                   "wavelength_nm": deepcopy(axis), "preprocessing": deepcopy(preprocessing),
                                   "effective_ns": max(selected_spectra[-1]["host_rx_monotonic_ns"], selected_forces[-1]["stamp"]),
                                   "force_zero": offsets.tolist(), "trigger": "operator_unloaded_confirmation"}
        self.forecast_reference_request = None
        self.forecast_reference_spectra = []
        self.forecast_reference_forces = []
        self._forecast_force_frames = sorted(forces, key=lambda row: row["stamp"])[-4096:]
        self._forecast_history_frames = deepcopy(self._forecast_force_frames[-512:])
        self._reset_forecast_history("无载参考已建立，开始连续历史预热")

    def _forecast_try_predict(self):
        with self.lock:
            metadata, reference = self.forecast_metadata, self.forecast_reference
            if not self.inference_active or metadata is None or reference is None or len(self.forecast_frames) < metadata["history_length"]:
                return
            spectra = deepcopy(self.forecast_frames[-metadata["history_length"]:])
            forces = deepcopy(self._forecast_force_frames)
            generation = self.forecast_generation
            model = self.forecast_model
            predictor = self._forecast_predictor
        from bisect import bisect_left
        aligned = []
        for spectrum in spectra:
            times = [row["stamp"] for row in forces]
            index = bisect_left(times, spectrum["stamp"])
            if index < len(times) and times[index] == spectrum["stamp"]:
                aligned.append(forces[index]["values"])
            elif 0 < index < len(times):
                left, right = forces[index-1], forces[index]
                gap = right["stamp"] - left["stamp"]
                if gap <= 0 or gap > 60_000_000 or max(spectrum["stamp"]-left["stamp"], right["stamp"]-spectrum["stamp"]) > 45_000_000:
                    return
                fraction = (spectrum["stamp"]-left["stamp"]) / gap
                aligned.append([a+(b-a)*fraction for a,b in zip(left["values"], right["values"])])
            else:
                return
        import numpy as np
        batch = np.asarray([[*row["delta"], *(np.asarray(wrench)-np.asarray(reference["force_zero"]))]
                            for row, wrench in zip(spectra, aligned)], dtype=np.float32)
        with self.lock:
            if generation != self.forecast_generation or not self.inference_active:
                return
            self._forecast_pending_input = (generation, batch, spectra, metadata, predictor, model)
            if self._forecast_worker_active:
                return
            self._forecast_worker_active = True
            worker = threading.Thread(target=self._forecast_worker, name="9FBG-timexer-live-predict", daemon=True)
            worker.start()

    def _forecast_worker(self):
        import numpy as np
        while True:
            with self.lock:
                pending = self._forecast_pending_input
                self._forecast_pending_input = None
                if pending is None:
                    self._forecast_worker_active = False
                    return
            generation, batch, spectra, metadata, predictor, model = pending
            try:
                normalization = metadata["normalization"]
                normalized = (batch - np.asarray(normalization["x_mean"], dtype=np.float32)) / np.asarray(normalization["x_scale"], dtype=np.float32)
                if predictor is None:
                    import torch
                    with torch.inference_mode():
                        network_output = model(torch.from_numpy(normalized[None, ...]))
                    if isinstance(network_output, (tuple, list)) and len(network_output) == 2:
                        wrench_output = network_output[0].detach().cpu().numpy()[0]
                        point_output = network_output[1].detach().cpu().numpy()[0]
                    else:
                        wrench_output = network_output.detach().cpu().numpy()[0]
                        point_output = None
                else:
                    predicted_output = predictor(normalized[None, ...])
                    if isinstance(predicted_output, (tuple, list)) and len(predicted_output) == 2:
                        wrench_output, point_output = (np.asarray(item)[0] for item in predicted_output)
                    else:
                        wrench_output, point_output = np.asarray(predicted_output)[0], None
                predicted = wrench_output * np.asarray(normalization["y_scale"], dtype=np.float32) + np.asarray(normalization["y_mean"], dtype=np.float32)
                recognition = None
                if point_output is not None:
                    from .timexer_labels import decode_point_logits
                    recognition = decode_point_logits(point_output, minimum_confidence=metadata.get("point_recognition", {}).get("minimum_confidence", 0.0))
                result = {"schema": "timexer_forecast_prediction_v1", "status": "有效未来预测",
                    "valid": True, "formal_ready": False, "comparison_ready": False,
                    "recognition_has_head": point_output is not None, "model_id": metadata["model_id"],
                    "model_sha256": metadata["model_sha256"], "axes": ["Fx", "Fy", "Fz", "Mx", "My", "Mz"],
                    "units": ["N", "N", "N", "N·m", "N·m", "N·m"], "history_length": metadata["history_length"],
                    "prediction_length": metadata["prediction_length"], "sample_rate_hz": metadata["sample_rate_hz"],
                    "forecast_wrench": predicted.tolist(), "source_frame_ids": [row["frame_id"] for row in spectra],
                    "source_end_monotonic_ns": spectra[-1]["stamp"], "forecast_horizon_s": metadata["prediction_length"] / metadata["sample_rate_hz"],
                    "reason": "研究用途未来六轴预测；不是当前测量或精度验证结果"}
                if recognition is not None:
                    class_label = recognition["labels"][recognition["class_index"]]
                    class_id = recognition["point_id"]
                    untrained = metadata.get("point_recognition", {}).get("untrained_classes", [])
                    recognition_trained = class_label not in untrained
                    result.update(point_logits_class=recognition["class_index"],
                                  point_candidate_id=class_id,
                                  recognized_point_id=class_id if recognition_trained and recognition["accepted"] else None,
                                  recognized_contact=recognition["contact"] if recognition_trained and recognition["accepted"] else None,
                                  recognition_confidence=recognition["confidence"],
                                  recognition_valid=recognition["accepted"] and recognition_trained,
                                  recognition_status=("有效点位识别" if recognition_trained and recognition["contact"] and recognition["accepted"] else
                                                      "模型判为无接触" if recognition_trained and not recognition["contact"] and recognition["accepted"] else
                                                      "点位类别未参与训练" if not recognition_trained else "识别置信度不足"),
                                  recognition_source=("tsmixer_v1" if metadata.get("method") == "tsmixer_forecast" else "timexer_v2") + "_trained_history_spectrum_and_wrench",
                                  recognition_trained_classes=[label for label in recognition["labels"] if label not in untrained])
                else:
                    result.update(recognition_valid=False, recognition_status="该旧版 TimeXer 模型不含识别头",
                                  recognition_source=None, point_candidate_id=None,
                                  recognized_point_id=None, recognition_confidence=None)
            except Exception as exc:
                result = {"schema": "timexer_forecast_prediction_v1", "status": "预测失败", "valid": False,
                          "formal_ready": False, "comparison_ready": False, "reason": str(exc)}
            with self.lock:
                if generation == self.forecast_generation and self.inference_active:
                    self.forecast_prediction = result
                    if result.get("valid") and result.get("forecast_wrench") and metadata["sample_rate_hz"] > 0:
                        first = result["forecast_wrench"][0]
                        if isinstance(first, list) and len(first) == 6 and all(type(v) in (int, float) and math.isfinite(v) for v in first):
                            candidate = {"source_end_ns": result["source_end_monotonic_ns"],
                                        "target_ns": result["source_end_monotonic_ns"] + round(1e9 / metadata["sample_rate_hz"]),
                                        "values": list(first)}
                            matched = next((row for row in reversed(self._forecast_force_frames)
                                            if abs(row["stamp"] - candidate["target_ns"]) <= 10_000_000), None)
                            if matched is not None:
                                self._forecast_match_force(matched)
                                if self._forecast_comparison is None or self._forecast_comparison.get("source_end_monotonic_ns") != candidate["source_end_ns"]:
                                    actual = [value - zero for value, zero in zip(matched["values"], self.forecast_reference["force_zero"])]
                                    self._forecast_comparison = {
                                        "source_end_monotonic_ns": candidate["source_end_ns"],
                                        "comparison_target_ns": candidate["target_ns"],
                                        "comparison_force_frame_id": matched["frame_id"],
                                        "comparison_force_stamp_ns": matched["stamp"],
                                        "wrench_pred": candidate["values"], "wrench_truth": actual,
                                        "wrench_error": [estimate - measured for estimate, measured in zip(candidate["values"], actual)],
                                    }
                            else:
                                self._forecast_pending_comparisons.append(candidate)
                                self._forecast_pending_comparisons = self._forecast_pending_comparisons[-32:]
                    self._forecast_comparison = None

    def _reset_forecast_history(self, reason):
        self.forecast_generation += 1
        self.forecast_frames = []
        self._forecast_force_frames = []
        self._forecast_history_frames = []
        self._forecast_pending_comparisons = []
        self._forecast_comparison = None
        self._forecast_pending_input = None
        self.forecast_prediction = {"schema": "timexer_forecast_prediction_v1", "status": "预热中", "valid": False,
                                    "formal_ready": False, "comparison_ready": False, "reason": reason}

    def on_result(self, frame, annotation=None):
        self.spectral_runtime.submit_result(frame, annotation)

    def stop_inference(self):
        with self.lock:
            self.inference_active = False
            self._inference_stopped = True
            self._inference_generation += 1
            self.spectral_runtime.stop_inference()
            self.forecast_model = None
            self._forecast_predictor = None
            self.forecast_reference = self.forecast_reference_request = None
            self.forecast_frames = []
            self.forecast_reference_spectra = self.forecast_reference_forces = []
            self._forecast_force_frames = []
            self._forecast_history_frames = []
            self._forecast_pending_comparisons = []
            self._forecast_comparison = None
            self.forecast_generation += 1
            self.forecast_prediction = {"schema": "timexer_forecast_prediction_v1", "status": "已结束", "valid": False,
                                        "formal_ready": False, "comparison_ready": False,
                                        "reason": "实时预测已结束，请重新载入模型并建立参考"}
            self._reset_truth_zero()
            reason = "推理已结束，请重新载入模型并明确确认无接触后建立新参考"
            self.test_reference["reason"] = self.truth_zero["reason"] = reason

    def require_reference_enabled(self):
        with self.lock:
            if self._inference_stopped and (self.bundle is not None or self.forecast_metadata is not None):
                raise ValueError("推理已结束，请先重新载入模型，再确认无接触并建立新参考")

    def _inactive_prediction(self):
        return {"valid": False, "status": "已结束" if self._inference_stopped else "尚未开始",
                "point_id": None, "force_N": None, "raw_force_N": None,
                "truth_force_N": None, "error_N": None, "wrench_pred": None,
                "wrench_truth": None, "wrench_error": None, "force_norm_N": None,
                "contact": False, "comparison_ready": False, "formal_ready": False,
                "reason": "推理已结束，请重新载入模型并明确确认无接触后建立新参考" if self._inference_stopped
                          else "请载入模型，并明确确认无接触后建立独立推理参考"}

    def request_truth_zero(self, context):
        with self.lock:
            self.require_reference_enabled()
            force = context.get("force") or {}
            tracker, frame = context.get("tracker") or {}, context.get("frame") or {}
            requested_ns = time.perf_counter_ns()
            if self.is_timexer() and (not force or force.get("stale") or not context.get("force_connected")):
                raise ValueError("TimeXer 实时预测需要已连接且新鲜的 PX6D 六轴源")
            self.test_reference = {"ready": False, "pending": True, "requested_ns": requested_ns,
                                   "previous_reference_version": tracker.get("reference_version", 0),
                                   "reference_version": None,
                                   "epoch": frame.get("stream_epoch", tracker.get("stream_epoch")),
                                   "algorithm_version": tracker.get("algorithm_version"),
                                   "config_version": tracker.get("config_version"),
                                   "reason": "等待本次明确无载后的新光学参考"}
            self.truth_zero = {"ready": False, "count": 0, "pending": bool(context.get("force_connected")),
                               "requested_ns": requested_ns, "epoch": force.get("stream_epoch"),
                               "force_sign": (self.bundle or {}).get("acquisition_provenance", {}).get("physical_definition", {}).get("force_sign", -1), "reason": "收集无载六轴零点" if context.get("force_connected") else "未连接 PX6D；仅建立 FBG 测试参考"}
            self._zero_samples, self._zero_seen = [], set()
            if self.is_spectral():
                self.spectral_runtime.request_reference(True, frame.get("stream_epoch"), requested_ns=requested_ns)
            elif self.is_timexer():
                self.forecast_reference = None
                self.forecast_reference_request = {"requested_ns": requested_ns,
                    "optical_epoch": frame.get("stream_epoch"), "force_epoch": force.get("stream_epoch")}
                self.forecast_reference_spectra = []
                self.forecast_reference_forces = []
                self._reset_forecast_history("正在采集无载光谱与六轴参考")

    def models(self):
        result = []
        from .model_history import model_path, _describe
        from .spectral_model import validate_metadata
        spectral = self.userdata / "spectral_models"
        if spectral.is_dir() and not spectral.is_symlink() and not (hasattr(spectral, "is_junction") and spectral.is_junction()):
            for directory in spectral.iterdir():
                try:
                    if not directory.is_dir() or directory.is_symlink() or directory.name.startswith("."):
                        continue
                    model_path(self.userdata, directory.name)
                    file = directory / "metadata.json"
                    if not file.is_file() or file.is_symlink() or file.stat().st_size > 32 * 1024 * 1024:
                        continue
                    data = validate_metadata(json.loads(file.read_text(encoding="utf-8")))
                    _validate_spectral_sources(self.userdata, data)
                    sources = _model_sources(self.userdata, data)
                    created = _model_time(data.get("created_utc"))
                    result.append({"model_id": directory.name, "model_kind": "spectral_gru", "method": data.get("method", "spectral_gru"),
                        "input_kind": data.get("input_kind", "delta_S"),
                        "method_label": _METHOD_LABELS[data.get("method", "spectral_gru")], "created_utc": data.get("created_utc"),
                        "created_local_minute": created.astimezone().strftime("%Y-%m-%d %H:%M") if created else None,
                        "formal_ready": False, "research_only": True, "point_ids": data["trained_point_ids"],
                        "source_session_ids": [source["session_id"] for source in sources], "source_records": sources,
                        "model_sha256": data["model_sha256"], "scope": "trained_points_spectral_research_only"})
                except (ValueError, OSError, TypeError, KeyError):
                    continue
        for directory_name, expected_kind, expected_method in (
                ("timexer_models", "timexer_forecaster", "timexer_forecast"),
                ("tsmixer_models", "tsmixer_forecaster", "tsmixer_forecast")):
            forecast_root = self.userdata / directory_name
            if not forecast_root.is_dir() or forecast_root.is_symlink() or (hasattr(forecast_root, "is_junction") and forecast_root.is_junction()):
                continue
            for directory in forecast_root.iterdir():
                try:
                    if not directory.is_dir() or directory.is_symlink() or directory.name.startswith("."):
                        continue
                    model_path(self.userdata, directory.name)
                    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
                    summary = _describe(self.userdata, directory.name, directory)
                    result.append({**summary, "model_id": directory.name, "model_kind": expected_kind,
                                   "method": expected_method, "method_label": _METHOD_LABELS[expected_method],
                                   "formal_ready": False, "research_only": True, "loadable": True,
                                   "scope": "offline_training_live_future_forecast_only",
                                   "forecast": {"history_length": metadata["history_length"],
                                                "prediction_length": metadata["prediction_length"],
                                                "sample_rate_hz": metadata["sample_rate_hz"],
                                                "evaluation": metadata["evaluation"]}})
                except (ValueError, OSError, TypeError, KeyError):
                    continue
        for directory, prefix, kind in (("models", "M", "full"), ("pilot_models", "P", "pilot")):
            path = self.userdata / directory
            if not path.is_dir():
                continue
            for file in path.glob(prefix + "*.json"):
                try:
                    if file.stat().st_size > 32 * 1024 * 1024:
                        continue
                    model_path(self.userdata, file.stem)
                    data = json.loads(file.read_text(encoding="utf-8"))
                    if not isinstance(data, dict):
                        continue
                    if kind == "pilot":
                        _validate_live_pilot(data, self.userdata)
                    else:
                        from .inversion import validate_bundle
                        validate_bundle(data)
                    sources = _model_sources(self.userdata, data)
                    ids = list(dict.fromkeys(record["data_id"] for record in sources if record["data_id"]))
                    created = _model_time(data.get("created_utc"))
                    result.append({"model_id": file.stem, "model_kind": kind,
                                   "created_utc": data.get("created_utc"),
                                   "created_minute": created.isoformat(timespec="minutes") if created else None,
                                   "created_local_minute": created.astimezone().strftime("%Y-%m-%d %H:%M") if created else None,
                                   "method": data.get("primary_method", "linear"),
                                   "method_label": _METHOD_LABELS.get(data.get("primary_method", "linear"), data.get("primary_method")),
                                   "formal_ready": False, "research_only": True,
                                   "point_ids": deepcopy(data.get("point_ids", [])),
                                   "scope": data.get("scope", "full_25_point_research_only" if kind == "full" else None),
                                   "source_session_ids": [record["session_id"] for record in sources],
                                   "data_id": ids[0] if len(ids) == 1 else "", "data_ids": ids,
                                   "source_records": sources,
                                   "data_started_utc": sources[0]["started_utc"] if len(sources) == 1 else None,
                                   "data_ended_utc": sources[0]["ended_utc"] if len(sources) == 1 else None,
                                   "data_started_minute": sources[0]["started_minute"] if len(sources) == 1 else None,
                                   "data_ended_minute": sources[0]["ended_minute"] if len(sources) == 1 else None,
                                   "source_manifest_verified": bool(sources) and all(record["manifest_verified"] for record in sources),
                                   "algorithm_version": data.get("algorithm_version"), "config_version": data.get("config_version")})
                except (ValueError, OSError, TypeError, KeyError, AttributeError):
                    continue
        result.sort(key=lambda row: (_model_time(row["created_utc"]) or datetime.min.replace(tzinfo=timezone.utc), row["model_id"]), reverse=True)
        return result

    def load(self, model_id):
        from .inversion import validate_bundle
        from .model_history import model_path
        self._refresh_spectral_training()
        with self.lock:
            if self.busy:
                raise ValueError("模型处理正在运行，请等待完成")
        checked = model_path(self.userdata, model_id)
        # Explicit registry branch: a spectral directory never enters a legacy validator.
        spectral_path = checked
        if model_id.startswith(("X", "T")):
            from .model_history import _describe
            from .spectral_model import file_digest, torch_module
            summary = _describe(self.userdata, model_id, checked)
            metadata_path = checked / "metadata.json"
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            expected_kind = "tsmixer_forecaster" if model_id.startswith("T") else "timexer_forecaster"
            if summary.get("model_kind") != expected_kind:
                raise ValueError("时序预测模型类型无效")
            if expected_kind == "tsmixer_forecaster":
                _repair_tsmixer_point_coverage(metadata)
            torch = torch_module()
            if expected_kind == "tsmixer_forecaster":
                from .tsmixer_model import build_network
            else:
                from .timexer_model import build_network
            model = build_network(metadata["architecture"]).float().cpu()
            weights_path = checked / "weights.pt"
            if file_digest(weights_path) != metadata.get("weights_sha256"):
                raise ValueError("时序预测模型权重哈希不匹配")
            state = torch.load(weights_path, map_location="cpu", weights_only=True)
            model.load_state_dict(state, strict=True)
            model.eval()
            with self.lock:
                if self.busy:
                    raise ValueError("模型处理正在运行，请等待完成")
                self.spectral_runtime.unload()
                self.bundle = None
                self.forecast_model, self.forecast_metadata = model, metadata
                self._forecast_has_point_head = bool(metadata.get("architecture", {}).get("position_head"))
                if self._forecast_has_point_head:
                    self._forecast_predictor = lambda batch: tuple(
                        output.detach().cpu().numpy() for output in model(torch.from_numpy(batch)))
                else:
                    self._forecast_predictor = lambda batch: model(torch.from_numpy(batch)).detach().cpu().numpy()
                self.forecast_epoch = self.forecast_force_epoch = None
                self.forecast_seen.clear()
                self.forecast_reference = self.forecast_reference_request = None
                self.forecast_reference_spectra = self.forecast_reference_forces = []
                self._forecast_force_frames = []
                self._forecast_history_frames = []
                self._forecast_pending_comparisons = []
                self._forecast_comparison = None
                self.inference_active, self._inference_stopped = True, False
                self._inference_generation += 1
                self.forecast_generation += 1
                self.forecast_frames = []
                self.forecast_prediction = {"schema": "timexer_forecast_prediction_v1", "status": "等待无载参考",
                    "valid": False, "formal_ready": False, "comparison_ready": False,
                    "recognition_has_head": self._forecast_has_point_head,
                    "model_id": model_id, "model_sha256": metadata["model_sha256"],
                    "history_length": metadata["history_length"], "prediction_length": metadata["prediction_length"],
                    "sample_rate_hz": metadata["sample_rate_hz"], "reason": "请明确确认无接触并建立本次光谱与六轴参考"}
                self.model_id, self.error = model_id, None
                self._reset_truth_zero()
                return {"model_id": model_id, "model_kind": expected_kind, "method": metadata["method"],
                    "method_label": _METHOD_LABELS[metadata["method"]], "research_only": True,
                    "model_sha256": metadata["model_sha256"],
                    "formal_ready": False, "inference_active": True,
                    "forecast": {"history_length": metadata["history_length"], "prediction_length": metadata["prediction_length"],
                                 "sample_rate_hz": metadata["sample_rate_hz"]}}
        if model_id.startswith("S"):
            root = self.userdata / "spectral_models"
            if root.is_symlink() or hasattr(root, "is_junction") and root.is_junction() or root.resolve().parent != self.userdata.resolve():
                raise ValueError("全谱模型目录超出允许位置")
            from .spectral_model import load_bundle
            bundle, model = load_bundle(spectral_path)
            if bundle.get("model_id") != model_id:
                raise ValueError("全谱模型标识与保存目录不一致")
            _validate_spectral_sources(self.userdata, bundle)
            with self.lock:
                if self.busy:
                    raise ValueError("模型处理正在运行，请等待完成")
                self.spectral_runtime.apply(bundle, model)
                self.model_id, self.bundle, self.error = model_id, bundle, None
                self.forecast_model = None
                self.forecast_metadata = None
                self.forecast_reference = self.forecast_reference_request = None
                self.forecast_frames = []
                self._forecast_force_frames = []
                self.inference_active, self._inference_stopped = True, False
                self._inference_generation += 1
                self._reset_truth_zero()
            return {"model_id": model_id, "model_kind": "spectral_gru", "point_ids": bundle["trained_point_ids"],
                    "method": bundle.get("method", "spectral_gru"), "input_kind": bundle.get("input_kind", "delta_S"),
                    "method_label": _METHOD_LABELS[bundle.get("method", "spectral_gru")],
                    "research_only": True, "formal_ready": False}
        kind = "pilot" if model_id.startswith("P") else "full"
        file = checked
        if not file.is_file() or file.stat().st_size > 32 * 1024 * 1024:
            raise ValueError("模型不存在或文件大小不合要求")
        bundle = json.loads(file.read_text(encoding="utf-8"))
        if kind == "pilot":
            _validate_live_pilot(bundle, self.userdata)
        else:
            validate_bundle(bundle)
        if bundle.get("algorithm_version") != ALGORITHM_VERSION or bundle.get("source_kind") != "hardware":
            raise ValueError("模型提峰算法与当前固定算法不一致")
        with self.lock:
            if self.busy:
                raise ValueError("模型处理正在运行，请等待完成")
            self.model_id, self.bundle, self.error = model_id, bundle, None
            self.inference_active, self._inference_stopped = True, False
            self._inference_generation += 1
            self.spectral_runtime.unload()
            self._reset_truth_zero()
        return {"model_id": model_id, "model_kind": kind, "point_ids": deepcopy(bundle.get("point_ids", [])),
                "method": bundle.get("primary_method", "linear"),
                "method_label": _METHOD_LABELS.get(bundle.get("primary_method", "linear"), bundle.get("primary_method")),
                "research_only": True, "formal_ready": False}

    def forget_models(self, model_ids):
        with self.lock:
            if self.model_id not in model_ids:
                return False
            if self.inference_active:
                raise ValueError("当前模型正在推理，请先结束推理")
            self.spectral_runtime.unload()
            self.stop_inference()
            self.model_id = self.bundle = None
            return True

    def _reset_truth_zero(self):
        self.truth_zero = {"ready": False, "pending": False, "count": 0,
                           "reason": "模型已改变，请确认当前无接触并建立独立测试参考"}
        self.test_reference = {"ready": False, "pending": False,
                               "reason": "模型已改变，请确认当前无接触并建立独立测试光学参考"}
        self._zero_samples, self._zero_seen = [], set()

    def _update_test_reference(self, tracker, source_kind, fresh_peaks):
        reference = self.test_reference
        if not (reference.get("ready") or reference.get("pending")):
            return
        age = tracker.get("display_age_ms")
        stale = tracker.get("display_stale") is True or type(age) in (int, float) and (not math.isfinite(age) or age > 1000)
        binding_changed = (source_kind != "hardware" or not reference.get("epoch") or
                           tracker.get("stream_epoch") != reference.get("epoch") or
                           any(tracker.get(key) != reference.get(key) for key in ("algorithm_version", "config_version")))
        version = tracker.get("reference_version")
        changed_ready = reference.get("ready") and (tracker.get("reference_pending") or version != reference.get("reference_version"))
        if stale or binding_changed or changed_ready:
            reference.update(ready=False, pending=False, reason="光谱已过期、采集时段或参考已改变，请重新确认无接触并建立测试参考")
            return
        stamp = tracker.get("host_rx_monotonic_ns")
        previous = reference.get("previous_reference_version")
        if reference.get("pending") and fresh_peaks and not tracker.get("reference_pending") and type(version) is int and type(previous) is int and version > previous and type(stamp) is int and stamp >= reference["requested_ns"]:
            reference.update(ready=True, pending=False, reference_version=version,
                             frame_id=tracker.get("frame_id"), committed_rx_ns=stamp,
                             reason="本次明确无载后的独立测试光学参考已就绪")

    def start_job(self, kind, session_ids, options=None):
        self._refresh_spectral_training()
        if kind not in {"preview", "build", "evaluate", "pilot", "train"}:
            raise ValueError("未知离线分析操作")
        if not isinstance(session_ids, list) or not session_ids:
            raise ValueError("请先选择已结束的实验会话")
        for value in session_ids:
            _id(value)
        if options is not None and not isinstance(options, dict):
            raise ValueError("训练与分析参数必须为对象")
        options = deepcopy(options or {})
        method = options.get("method", "linear")
        if kind == "train" and not isinstance(options.get("method", "linear"), str):
            raise ValueError("训练方法必须为有效的方法名称")
        if kind == "train" and options.get("method") not in {"spectral_gru", "drift_gru", "timexer_forecast", "tsmixer_forecast"} and (
                "training_mode" in options or "base_model_id" in options):
            raise ValueError("继承权重微调仅支持 MLP＋GRU 模型")
        if options.get("allow_synthetic") or options.get("allow_synthetic_diagnostics") or options.get("formal_ready") or options.get("drift_ranges_confirmed"):
            raise ValueError("不能通过界面参数替代真实算法比较、漂移证据或正式训练门")
        is_spectral_input = method in {"spectral_gru", "drift_gru", "timexer_forecast", "tsmixer_forecast"}
        if kind == "train" and is_spectral_input:
            from .spectral_training import SpectralTrainingManager
            with self.lock:
                if self.busy:
                    raise ValueError("已有模型处理任务，请等待完成")
                if self.spectral_training is None:
                    self.spectral_training = SpectralTrainingManager(self.userdata)
                # Reserve the analysis slot before releasing the realtime lock.
                # Parent/source preflight and spawning can perform disk IO.
                self._spectral_starting = self.busy = True
            try:
                result = self.spectral_training.start(deepcopy(session_ids), options)
            except Exception:
                with self.lock:
                    self._spectral_starting = self.busy = False
                raise
            with self.lock:
                self.training = deepcopy(self.spectral_training.status())
                self.busy = bool(self.training.get("busy", self.training.get("active", True)))
                self.job_id, self.error = self.training.get("job_id"), None
                self.job_progress = deepcopy(self.training)
                self._spectral_starting = False
                return {"busy": self.busy, "job_id": self.job_id, "training": deepcopy(self.training)}
        if options.get("allow_synthetic") or options.get("allow_synthetic_diagnostics") or options.get("formal_ready") or options.get("drift_ranges_confirmed"):
            raise ValueError("不能通过界面参数替代真实算法比较、漂移证据或正式训练门")
        if kind in {"pilot", "train"}:
            from .experiment import get_session
            if kind == "pilot" and len(session_ids) != 1:
                raise ValueError("少量点分轮验证请选择一个 A 或 B 批已保存会话")
            if kind == "train" and (len(session_ids) > 100 or len(set(session_ids)) != len(session_ids)):
                raise ValueError("训练请选择 1～100 个不重复的 A 或 B 批已保存会话")
            _training_source_paths(self.userdata, session_ids)
            physical, conditions, first_settings = None, None, None
            for session_id in session_ids:
                manifest = get_session(self.userdata, session_id)
                if manifest.get("settings", {}).get("batch") not in {"A", "B"}:
                    raise ValueError("训练请选择 A 或 B 批；C 批是保留数据，不参与训练")
                if kind == "train":
                    if manifest.get("kind") != "9fbg_calibration_experiment_v1" or manifest.get("complete") is not True:
                        raise ValueError("请选择已完整保存的实验会话进行训练")
                    signature = _physical_definition(manifest["settings"])
                    declared_conditions = _training_conditions(manifest["settings"])
                    if physical is not None and physical != signature:
                        raise _incompatible_sources("不能混合不同触觉件、点位坐标或法向力定义的会话", session_id, manifest["settings"], session_ids[0], first_settings)
                    if conditions is not None and conditions != declared_conditions:
                        raise _incompatible_sources("不能混合不同装夹方式或温度环境条件的会话；留空须与留空一致", session_id, manifest["settings"], session_ids[0], first_settings)
                    if first_settings is None:
                        first_settings = manifest["settings"]
                    physical, conditions = signature, declared_conditions
            if kind == "train":
                if not isinstance(options.get("method", "linear"), str) or options.get("method", "linear") not in _METHOD_LABELS:
                    raise ValueError("训练方法必须为加权最小二乘或小型 MLP")
                options.setdefault("method", "linear")
        with self.lock:
            if self.busy:
                raise ValueError("已有模型处理任务，请等待完成")
            if kind == "evaluate" and self.bundle is None:
                raise ValueError("请先建立或载入模型")
            self.busy, self.error = True, None
            self.job_progress = {"stage": "验证原始来源并补算全部光谱"}
            self.job_id = "J" + uuid.uuid4().hex
            if kind == "train":
                method = options["method"]
                self.training = {"job_id": self.job_id, "busy": True, "status": "running", "progress_percent": 0,
                                 "stage": "开始校验已保存的原始数据", "method": method, "method_label": _METHOD_LABELS[method],
                                 "error": None, "model_id": None, "point_ids": [], "session_ids": deepcopy(session_ids),
                                 "created_utc": None, "created_local_minute": None}
                self.job_progress = deepcopy(self.training)
            response = {"busy": True, "job_id": self.job_id}
            if kind == "train":
                response["training"] = deepcopy(self.training)
            thread = threading.Thread(target=self._work, args=(kind, deepcopy(session_ids), options), name="9FBG-analysis", daemon=True)
            thread.start()
        return response

    def _work(self, kind, session_ids, options):
        pending_model = None
        try:
            from .inversion import fit_models, evaluate_models, preview_rows, validate_bundle
            rows, provenance = load_rows(self.userdata, session_ids,
                                         (lambda value: self._training_progress(value, "source")) if kind == "train" else self._progress)
            if kind == "build" and any(row["split"] == "C" for row in rows):
                raise ValueError("建立模型仅选择 A 训练与 B 验证会话；C 批保留到明确执行独立评估")
            if kind == "evaluate":
                expected = self.bundle.get("acquisition_provenance", {}).get("physical_definition")
                if not expected or provenance["physical_definition"] != expected:
                    raise ValueError("独立评估的触觉件、25 点坐标或法向力定义与当前模型不一致")
            if kind == "train":
                self._training_progress({"stage": "原始光谱补算完成，生成训练特征表", "progress_percent": 45}, "overall")
            else:
                self._progress({"stage": "生成特征表与分析研究模型"})
            output = self.userdata / "analyses" / self.job_id
            output.mkdir(parents=True, exist_ok=False)
            with (output / "aligned_features.jsonl").open("x", encoding="utf-8") as stream:
                for row in rows:
                    stream.write(json.dumps(clean(row), ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
            if kind == "preview":
                report = preview_rows(rows)
            elif kind == "build":
                bundle = fit_models(rows, options)
                validate_bundle(bundle)
                bundle["acquisition_provenance"] = provenance
                physical = provenance["physical_definition"]
                bundle["grid"]["point_grid"] = deepcopy(physical["point_grid"])
                if "coordinate_definition" in physical:
                    coordinates = deepcopy(physical["coordinate_definition"])
                    bundle["grid"]["coordinate_definition"] = coordinates
                    if isinstance(coordinates, dict) and coordinates.get("schema") == "bottom_left_xy_v1":
                        bundle["grid"]["order"] = "P01_bottom_left_row_major_x_right_y_up"
                bundle["created_utc"] = datetime.now(timezone.utc).isoformat()
                bundle.pop("bundle_sha256")
                bundle["bundle_sha256"] = hashlib.sha256(json.dumps(bundle, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()
                validate_bundle(bundle)
                model_id = "M" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8]
                models = self.userdata / "models"
                models.mkdir(parents=True, exist_ok=True)
                with (models / (model_id + ".json")).open("x", encoding="utf-8") as stream:
                    json.dump(clean(bundle), stream, ensure_ascii=False, allow_nan=False)
                report = evaluate_models(bundle, rows)
                with self.lock:
                    if not self._inference_stopped:
                        self.bundle, self.model_id = bundle, model_id
                        self.inference_active = False
                        self._inference_generation += 1
                        self.spectral_runtime.stop_inference()
                        self._reset_truth_zero()
            elif kind in {"pilot", "train"}:
                from .pilot import fit_pilot, save_pilot_model
                result = fit_pilot(rows, options, progress=lambda value: self._training_progress(value, "fit")) if kind == "train" else fit_pilot(rows, options)
                report = result["report"]
                model = result["model"]
                model["acquisition_provenance"] = provenance
                model["created_utc"] = datetime.now(timezone.utc).isoformat()
                model.pop("model_sha256")
                model["model_sha256"] = hashlib.sha256(json.dumps(model, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()
                pilot_id = "P" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8]
                models = self.userdata / "pilot_models"
                models.mkdir(parents=True, exist_ok=True)
                model_path = models / (pilot_id + ".json")
                if kind == "train":
                    self._training_progress({"stage": "保存训练模型与来源记录", "progress_percent": 95}, "overall")
                if kind == "train":
                    _validate_live_pilot(model, self.userdata)
                    pending_model = models / ("." + pilot_id + ".json.pending")
                    save_pilot_model(model, pending_model)
                else:
                    save_pilot_model(model, model_path)
                # Pilot results never replace the separate 25-point live model.
                report.update(pilot_model_id=pilot_id, pilot_model_path=str(model_path),
                              model_sha256=model["model_sha256"])
            else:
                report = evaluate_models(self.bundle, rows)
            report.update(kind=kind, provenance=provenance, formal_ready=False,
                          created_utc=datetime.now(timezone.utc).isoformat(),
                          aligned_table=str(output / "aligned_features.jsonl"),
                          model_id=None if kind in {"pilot", "train"} else model_id if kind == "build" else self.model_id)
            (output / "report.json").write_text(json.dumps(clean(report), ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
            if kind == "train":
                pending_model.replace(model_path)
                pending_model = None
            with self.lock:
                if kind == "train":
                    created = _model_time(model["created_utc"])
                    self.training.update(busy=False, status="completed", progress_percent=100, stage="训练模型已保存，请手动载入后进行模型推理",
                                         model_id=pilot_id, point_ids=deepcopy(model["point_ids"]), created_utc=model["created_utc"],
                                         created_local_minute=created.astimezone().strftime("%Y-%m-%d %H:%M"))
                    self.job_progress = deepcopy(self.training)
                else:
                    self.report, self.report_id = report, self.job_id
        except Exception as exc:
            with self.lock:
                self.error = "离线分析失败：" + str(exc)
                if kind == "train":
                    self.error = "训练失败：" + str(exc)
                    self.training.update(busy=False, status="failed", error=self.error, stage="训练失败；没有完成新模型")
                    self.job_progress = deepcopy(self.training)
        finally:
            if pending_model is not None:
                try:
                    pending_model.unlink(missing_ok=True)
                except OSError:
                    pass
            with self.lock:
                self.busy = False

    def _progress(self, value):
        with self.lock:
            self.job_progress = deepcopy(value)

    def _training_progress(self, value, phase):
        details = deepcopy(value)
        with self.lock:
            if self.training.get("status") != "running":
                return
            percent = self.training["progress_percent"]
            if phase == "source":
                if details.get("session_id") != self.training.get("session_id"):
                    for field in ("file", "verified_files", "total_files", "processed", "total", "source_progress_percent"):
                        self.training.pop(field, None)
                if "file" in details:
                    for field in ("processed", "total", "source_progress_percent"):
                        self.training.pop(field, None)
                elif "processed" in details:
                    for field in ("file", "verified_files", "total_files", "source_progress_percent"):
                        self.training.pop(field, None)
                local_percent = details.get("source_progress_percent", 0) * .45
                completed, total = details.get("verified_files"), details.get("total_files")
                if type(completed) is int and type(total) is int and total > 0:
                    local_percent = 10 * max(0, min(1, completed / total))
                else:
                    completed, total = details.get("processed"), details.get("total")
                    if type(completed) is int and type(total) is int and total > 0:
                        local_percent = 10 + 35 * max(0, min(1, completed / total))
                    details.setdefault("stage", "按保存的参考逐帧补算原始光谱")
                index, count = details.get("session_index", 1), details.get("session_count", 1)
                if type(index) is int and type(count) is int and 1 <= index <= count:
                    percent = (45 * (index - 1) + max(0, min(45, local_percent))) / count
            elif phase == "fit":
                completed = details.get("progress_percent")
                if type(completed) in (int, float) and math.isfinite(completed):
                    percent = 45 + .5 * max(0, min(100, completed))
                for field in ("fold", "epoch", "epochs"):
                    if field not in details:
                        self.training.pop(field, None)
                stage = details.get("stage")
                details["stage_code"] = stage
                details["stage"] = {"prepare": "检查训练点与完整轮次", "cv_fit": "训练分轮检查模型",
                                    "cv_evaluate": "检查留出的完整轮次", "final_fit": "训练全部合格轮次模型",
                                    "validate": "校验训练模型参数", "complete": "训练计算完成，等待保存"}.get(stage, "执行模型训练")
            else:
                percent = details.get("progress_percent", percent)
            details.pop("progress_percent", None)
            self.training.update(details)
            self.training["progress_percent"] = max(self.training["progress_percent"], min(99, percent))
            self.job_progress = deepcopy(self.training)

    def full_report(self):
        with self.lock:
            return deepcopy(self.report or {"reason": "尚无分析报告"})

    def snapshot(self, tracker=None, force=None, sync=None, experiment=None, *, source_kind=None):
        self._refresh_spectral_training()
        from .inversion import predict
        from .pilot import MODEL_SCHEMA as PILOT_SCHEMA, predict_pilot
        tracker, experiment = tracker or {}, experiment or {}
        peaks = tracker.get("peaks", [])
        by_id = {row.get("id"): row for row in peaks}
        fresh_peaks = (source_kind == "hardware" and len(peaks) == 9 and
                       set(by_id) == {f"FBG{i}" for i in range(1, 10)} and
                       not tracker.get("display_stale") and not tracker.get("reference_pending") and
                       all(row.get("valid") and not row.get("stale") and type(row.get("drift_nm")) in (int, float) and math.isfinite(row["drift_nm"]) for row in by_id.values()))
        spectral_state = None
        timexer_state = None
        with self.lock:
            if self.is_timexer():
                metadata = self.forecast_metadata
                reference = self.forecast_reference
                prediction = deepcopy(self.forecast_prediction)
                comparison = self._forecast_comparison
                if (prediction.get("valid") is True and comparison is not None
                        and comparison.get("source_end_monotonic_ns") == prediction.get("source_end_monotonic_ns")
                        and type(comparison.get("comparison_force_stamp_ns")) is int
                        and 0 <= time.perf_counter_ns() - comparison["comparison_force_stamp_ns"] <= 250_000_000):
                    prediction.update(deepcopy(comparison), comparison_ready=True)
                else:
                    prediction["comparison_ready"] = False
                stamp = prediction.get("source_end_monotonic_ns")
                age = (time.perf_counter_ns() - stamp) / 1e6 if type(stamp) is int else None
                if age is not None and (age < 0 or age > 1000):
                    prediction.update(valid=False, status="预测已过期", forecast_wrench=None,
                                      reason="预测窗口已过期，等待新的连续历史窗口")
                timexer_state = {"busy": self.busy, "error": self.error, "job_id": self.job_id,
                    "report_id": self.report_id, "model_id": self.model_id, "model_kind": metadata["model_kind"],
                    "method": metadata["method"], "formal_ready": False, "research_only": True,
                    "model_sha256": metadata["model_sha256"], "inference_active": self.inference_active,
                    "training": deepcopy(self.training), "job_progress": deepcopy(self.job_progress),
                    "forecast": {"history_length": metadata["history_length"], "prediction_length": metadata["prediction_length"],
                                 "sample_rate_hz": metadata["sample_rate_hz"], "recognition_has_head": self._forecast_has_point_head},
                    "forecast_force_history": ([{**row, "values": [value - offset for value, offset in zip(row["values"], reference["force_zero"])]}
                                                 for row in self._forecast_history_frames[-512:]] if isinstance(reference, dict) else []),
                    "forecast_force_zero": deepcopy(reference.get("force_zero")) if isinstance(reference, dict) else None,
                    "model_definition": deepcopy(metadata.get("acquisition_provenance", {}).get("physical_definition")),
                    "test_reference": {"ready": self.forecast_reference is not None,
                        "pending": self.forecast_reference_request is not None,
                        "reason": "无载光谱与六轴参考已就绪" if self.forecast_reference else prediction.get("reason", "请明确确认无接触并建立参考")},
                    "prediction": prediction}
            elif self.is_spectral():
                spectral_state = self._spectral_snapshot(force, experiment, source_kind)
                spectral_generation = self._inference_generation
            else:
                bundle, zero = self.bundle, deepcopy(self.truth_zero)
                inference_active, generation = self.inference_active, self._inference_generation
                if (zero.get("ready") or zero.get("pending")) and (not force or force.get("stale") or force.get("stream_epoch") != zero.get("epoch")):
                    zero.update(ready=False, pending=False, offsets=None, reason="PX6D 已断开、过期或时段改变；测试真值零点需重新确认")
                    self.truth_zero = deepcopy(zero)
                    self._zero_samples, self._zero_seen = [], set()
                self._update_test_reference(tracker, source_kind, fresh_peaks)
                test_reference = deepcopy(self.test_reference)
                base = {"busy": self.busy, "error": self.error, "job_id": self.job_id,
                    "report_id": self.report_id, "model_id": self.model_id, "formal_ready": False,
                    "model_kind": ("pilot" if bundle.get("schema") == PILOT_SCHEMA else "full") if bundle else None,
                    "trained_point_ids": deepcopy(bundle.get("point_ids", [point["id"] for point in bundle.get("grid", {}).get("point_grid", [])])) if bundle else [],
                    "model_sha256": bundle.get("model_sha256", bundle.get("bundle_sha256")) if bundle else None,
                    "job_progress": dict(self.job_progress),
                    "training": dict(self.training), "inference_active": inference_active,
                    "model_definition": deepcopy((bundle or {}).get("acquisition_provenance", {}).get("physical_definition")),
                    "report": {key: deepcopy(self.report[key]) for key in ("kind", "formal_ready", "quality_summary", "model_id", "pilot_model_id", "summary", "scope") if self.report and key in self.report},
                        "truth_zero": zero, "test_reference": test_reference}
        if timexer_state is not None:
            return clean(timexer_state)
        if spectral_state is not None:
            # A published bundle and nested training values are replaced, never
            # edited in place. Copy/normalise the large reporting payload only
            # after releasing the lock also acquired by the force reader.
            runtime_generation = spectral_state.pop("_runtime_generation")
            result = clean(spectral_state)
            with self.lock, self.spectral_runtime.lock:
                if (spectral_generation != self._inference_generation
                        or runtime_generation != self.spectral_runtime.generation):
                    result["inference_active"] = self.inference_active
                    result["prediction"] = self._inactive_prediction()
                    if self.inference_active:
                        result["prediction"].update(status="无效", reason="模型、参考或推理状态已改变，请读取最新状态")
                    result["test_reference"].update(ready=False, pending=False,
                        reason="模型、参考或推理状态已改变，请读取最新状态")
                    result["truth_zero"] = deepcopy(self.truth_zero)
            return result
        prediction = {"status": "尚无模型", "point_id": None, "force_N": None, "truth_force_N": None,
                      "error_N": None, "comparison_ready": False,
                      "reason": "请先在训练页训练模型，再选择并载入模型进行模型推理"}
        if not inference_active and (bundle or self._inference_stopped):
            prediction = self._inactive_prediction()
        if bundle and inference_active:
            baseline = experiment.get("baseline") or {}
            experiment_reference = bool(experiment.get("running") and baseline.get("ready") and
                                        baseline.get("reference_version") == tracker.get("reference_version") and
                                        baseline.get("optical_epoch") and baseline.get("optical_epoch") == tracker.get("stream_epoch") and
                                        all(baseline.get(key) == tracker.get(key) for key in ("algorithm_version", "config_version")))
            reference_ready = experiment_reference if experiment.get("running") else test_reference.get("ready") is True
            valid = fresh_peaks and reference_ready
            if tracker.get("algorithm_version") != bundle.get("algorithm_version") or tracker.get("config_version") != bundle.get("config_version"):
                valid = False
            definition = bundle.get("acquisition_provenance", {}).get("physical_definition")
            context_match = True
            if experiment.get("running") and definition:
                active_definition = _physical_definition(experiment.get("settings", {}))
                if active_definition != definition:
                    valid = False
                    context_match = False
            if valid:
                x_pm = [by_id[f"FBG{i}"]["drift_nm"]*1000 for i in range(1,10)]
                # Neither force truth nor operator-selected point enters inversion.
                predictor = predict_pilot if bundle.get("schema") == PILOT_SCHEMA else predict
                prediction = predictor(bundle, x_pm, {"source_kind": source_kind, "algorithm_version": tracker.get("algorithm_version"), "config_version": tracker.get("config_version")})
                # These are the exact nine features used by this prediction,
                # never a later frame copied during manual judgement.
                prediction["x_pm"] = x_pm
            else:
                prediction = {"status": "无效", "point_id": None, "force_N": None,
                              "reason": "当前会话的触觉件、点位坐标或力定义与模型不一致" if not context_match else
                                        "当前试次基线或独立测试光学参考未就绪，请明确确认无接触后建立参考" if not reference_ready else
                                        "九峰、基线、算法或配置不满足当前模型输入要求"}
            prediction.update(truth_force_N=None, error_N=None, formal_ready=False)
            offsets, epoch, sign = zero.get("offsets"), zero.get("epoch"), zero.get("force_sign", -1)
            if experiment_reference and baseline.get("force_zero"):
                offsets, epoch = baseline["force_zero"], baseline.get("force_epoch")
                sign = experiment.get("settings", {}).get("force_sign", -1)
            if reference_ready and context_match and force and not force.get("stale") and sync and sync.get("valid") and sync.get("spectrum_frame_id") == tracker.get("frame_id") and sync.get("spectrum_stream_epoch", tracker.get("stream_epoch")) == tracker.get("stream_epoch") and sync.get("force_stream_epoch") == epoch and offsets and len(sync.get("force_values") or []) == 6:
                truth = sign * (sync["force_values"][2] - offsets[2])
                prediction["truth_force_N"] = truth
                if prediction.get("status") == "有效估计" and type(prediction.get("force_N")) in (int, float):
                    prediction["error_N"] = prediction["force_N"] - truth
            identity = {"model_checksum": base["model_sha256"], "frame_id": tracker.get("frame_id"),
                        "optical_epoch": tracker.get("stream_epoch"), "force_epoch": epoch,
                        "reference_version": tracker.get("reference_version"),
                        "algorithm_version": tracker.get("algorithm_version"), "config_version": tracker.get("config_version")}
            prediction["prediction_context"] = identity
            if prediction.get("truth_force_N") is not None:
                prediction["truth_context"] = deepcopy(identity)
            prediction["comparison_ready"] = bool(valid and not experiment.get("running")
                                                   and test_reference.get("ready") and zero.get("ready")
                                                   and tracker.get("reference_frozen") is True
                                                   and sync and sync.get("matched") is True
                                                   and sync.get("spectrum_stream_epoch") == tracker.get("stream_epoch")
                                                   and type(prediction.get("truth_force_N")) in (int, float)
                                                   and math.isfinite(prediction["truth_force_N"])
                                                   and prediction["truth_force_N"] > 0.05
                                                   and prediction.get("status") in {"有效估计", "定位不确定", "超范围", "无接触"})
        with self.lock:
            if generation != self._inference_generation:
                prediction = self._inactive_prediction()
                if self.inference_active:
                    prediction.update(status="无效", reason="模型或推理状态已改变，请读取最新状态")
                base.update(inference_active=self.inference_active, truth_zero=deepcopy(self.truth_zero),
                            test_reference=deepcopy(self.test_reference))
        result = clean({**base, "prediction": prediction})
        with self.lock:
            if generation != self._inference_generation:
                result["inference_active"] = self.inference_active
                result["prediction"] = self._inactive_prediction()
                if self.inference_active:
                    result["prediction"].update(status="无效", reason="模型或推理状态已改变，请读取最新状态")
                result["truth_zero"] = deepcopy(self.truth_zero)
                result["test_reference"] = deepcopy(self.test_reference)
        return result

    def _spectral_snapshot(self, force, experiment, source_kind):
        # Reading cached inference cannot append a frame or invoke the network.
        with self.lock:
            runtime = self.spectral_runtime.snapshot()
            zero = deepcopy(self.truth_zero)
            if (zero.get("ready") or zero.get("pending")) and (not force or force.get("stale") or force.get("stream_epoch") != zero.get("epoch")):
                zero.update(ready=False, pending=False, offsets=None, reason="PX6D 已断开或时段改变，请重新确认测试零点")
                self.truth_zero = deepcopy(zero)
            reference = runtime["reference"]
            requested = self.test_reference.get("requested_ns")
            independent_ready = bool(reference and not experiment.get("running") and source_kind == "hardware"
                and type(requested) is int and reference.get("requested_ns") == requested
                and reference.get("trigger") == "operator_unloaded_confirmation"
                and reference.get("stream_epoch") == self.test_reference.get("epoch"))
            self.test_reference.update(ready=independent_ready,
                pending=bool(runtime["reference_pending"] and type(requested) is int and not experiment.get("running")),
                reference_id=reference.get("reference_id") if reference else None,
                count=runtime["reference_count"], reason=("独立九路漂移无载参考已就绪" if self.spectral_runtime.is_drift() else "独立全谱无载参考已就绪") if independent_ready else
                    "推理已结束，请重新载入模型并明确确认无接触后建立新参考" if self._inference_stopped else
                    ("请明确确认无接触并建立本次独立九路漂移参考" if self.spectral_runtime.is_drift() else "请明确确认无接触并建立本次独立全谱参考"))
            bundle = self.bundle
            return {"_runtime_generation": runtime["generation"],
                "busy": self.busy, "error": self.error, "job_id": self.job_id,
                "report_id": self.report_id, "model_id": self.model_id, "formal_ready": False,
                "model_kind": "spectral_gru", "method": bundle.get("method", "spectral_gru"),
                "input_kind": bundle.get("input_kind", "delta_S"),
                "model_sha256": bundle["model_sha256"], "inference_active": self.inference_active,
                "trained_point_ids": list(bundle["trained_point_ids"]), "training": dict(self.training),
                "job_progress": dict(self.job_progress), "truth_zero": zero,
                "test_reference": deepcopy(self.test_reference), "spectral_reference": reference,
                "model_definition": bundle.get("acquisition_provenance", {}).get("physical_definition"),
                "report": bundle.get("evaluation", {}), "inference_metrics": runtime["metrics"],
                "prediction": runtime["prediction"]}
