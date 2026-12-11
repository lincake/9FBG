import time

import numpy as np
import pytest


def test_timexer_forecast_shapes_and_gradients():
    torch = pytest.importorskip("torch")
    from ninefbg.timexer_model import build_network

    config = {
        "context_length": 32,
        "prediction_length": 5,
        "patch_length": 8,
        "model_dim": 32,
        "attention_heads": 4,
        "encoder_layers": 1,
        "feed_forward_dim": 64,
        "dropout": 0.1,
    }
    model = build_network(config)
    output = model(torch.randn(2, 32, 518))
    assert output.shape == (2, 5, 6)
    assert torch.isfinite(output).all()
    output.square().mean().backward()
    assert any(parameter.grad is not None and torch.isfinite(parameter.grad).all()
               for parameter in model.parameters())


def test_timexer_position_head_shapes_and_gradients():
    torch = pytest.importorskip("torch")
    from ninefbg.timexer_model import build_network

    config = {"context_length": 16, "prediction_length": 3, "patch_length": 8,
              "model_dim": 16, "attention_heads": 2, "encoder_layers": 1,
              "feed_forward_dim": 32, "dropout": 0., "position_head": True}
    wrench, point = build_network(config)(torch.randn(2, 16, 518))
    assert wrench.shape == (2, 3, 6)
    assert point.shape == (2, 26)
    (wrench.square().mean() + point.square().mean()).backward()
    assert any(parameter.grad is not None and torch.isfinite(parameter.grad).all()
               for parameter in build_network(config).parameters())


def test_timexer_rejects_incompatible_shapes():
    torch = pytest.importorskip("torch")
    from ninefbg.timexer_model import build_network

    model = build_network({"context_length": 16, "prediction_length": 2, "patch_length": 8,
                           "model_dim": 16, "attention_heads": 2, "encoder_layers": 1,
                           "feed_forward_dim": 32, "dropout": 0.0})
    with pytest.raises(ValueError):
        model(torch.randn(1, 15, 518))
    with pytest.raises(ValueError):
        build_network({"context_length": 17, "prediction_length": 2, "patch_length": 8,
                       "model_dim": 16, "attention_heads": 2, "encoder_layers": 1,
                       "feed_forward_dim": 32, "dropout": 0.0})


def test_timexer_configurable_task_windows_validate():
    from ninefbg.spectral_training import checked_options

    options = checked_options({"method": "timexer_forecast", "context_length": 96, "prediction_length": 12})
    assert options["context_length"] == 96 and options["prediction_length"] == 12
    assert options["position_loss_weight"] == 1.
    assert options["position_loss_weight"] <= 100
    with pytest.raises(ValueError):
        checked_options({"method": "timexer_forecast", "context_length": 65})
    with pytest.raises(ValueError):
        checked_options({"method": "timexer_forecast", "prediction_length": 0})
    with pytest.raises(ValueError):
        checked_options({"method": "timexer_forecast", "position_loss_weight": 0})
    with pytest.raises(ValueError):
        checked_options({"method": "timexer_forecast", "position_loss_weight": 101})


def test_timexer_point_logits_decode_point_and_no_contact():
    from ninefbg.timexer_labels import decode_point_logits

    logits = np.full(26, -10., dtype=np.float32)
    logits[6] = 10.
    point = decode_point_logits(logits, minimum_confidence=.6)
    assert point["point_id"] == "P07" and point["contact"] and point["accepted"]
    assert point["confidence"] > .99

    logits[:] = -10.
    logits[25] = 10.
    no_contact = decode_point_logits(logits, minimum_confidence=.6)
    assert no_contact["point_id"] is None and not no_contact["contact"] and no_contact["accepted"]


def test_timexer_point_logits_reject_invalid_and_uncertain_values():
    from ninefbg.timexer_labels import decode_point_logits

    with pytest.raises(ValueError, match="26 个"):
        decode_point_logits([1., 2.])
    result = decode_point_logits(np.zeros(26), minimum_confidence=.6)
    assert result["accepted"] is False


def _controller(tmp_path):
    from ninefbg.analysis import AnalysisController
    from ninefbg.spectral_runtime import SpectralRuntime

    controller = AnalysisController(tmp_path)
    controller.spectral_runtime.close()
    controller.spectral_runtime = SpectralRuntime()
    return controller


def _wrench_frame(stamp, frame_id, values):
    return {"source_kind": "hardware", "time_quality": "host_rx_approx", "valid": True, "stale": False,
            "host_rx_monotonic_ns": stamp, "stream_epoch": "force-epoch", "frame_id": frame_id,
            "axes": ["Fx", "Fy", "Fz", "Mx", "My", "Mz"],
            "units": ["N", "N", "N", "N·m", "N·m", "N·m"], "force_values": values}


def _spectrum_frame(stamp, frame_id, values, axis):
    return {"source_kind": "hardware", "time_quality": "host_rx_approx", "valid": True,
            "host_rx_monotonic_ns": stamp, "stream_epoch": "optical-epoch", "frame_id": frame_id,
            "intensity": values, "wavelength_nm": axis, "preprocessing": {}}


def test_timexer_v2_manifest_requires_declared_point_head(tmp_path):
    import hashlib
    import json
    from ninefbg.model_history import _describe

    model_id = "Xv2fixture"
    model_dir = tmp_path / "timexer_models" / model_id
    model_dir.mkdir(parents=True)
    metadata = {
        "schema": "9fbg_timexer_forecast_v2", "model_kind": "timexer_forecaster",
        "method": "timexer_forecast", "model_id": model_id, "formal_ready": False,
        "license": "MIT", "created_utc": "2026-11-09T00:00:00+00:00",
        "architecture": {"position_head": True},
        "point_recognition": {
            "class_count": 26, "label_order": [f"P{i:02d}" for i in range(1, 26)] + ["NO_CONTACT"],
            "supervision": "trusted_position_mask_plus_trusted_no_contact_masked_ambiguous",
            "minimum_confidence": .60, "untrained_classes": ["P25"],
        },
        "history_length": 64, "prediction_length": 8, "sample_rate_hz": 25.,
        "normalization": {}, "evaluation": {}, "weights_sha256": "0" * 64,
    }
    def digest(value):
        raw = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False,
                         separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()
    metadata["model_sha256"] = digest(metadata)
    (model_dir / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    (model_dir / "weights.pt").write_bytes(b"fixture")
    description = _describe(tmp_path, model_id, model_dir, verify_weights=False)
    assert description["model_kind"] == "timexer_forecaster"
    assert description["model_sha256"] == metadata["model_sha256"]
    metadata["point_recognition"]["minimum_confidence"] = .1
    metadata["model_sha256"] = digest({key: value for key, value in metadata.items() if key != "model_sha256"})
    (model_dir / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="识别头定义无效"):
        _describe(tmp_path, model_id, model_dir, verify_weights=False)


def test_timexer_first_future_step_compares_only_matching_later_source_frame(tmp_path):
    controller = _controller(tmp_path)
    controller.forecast_metadata = {"model_id": "Xfixture", "model_sha256": "b" * 64,
        "history_length": 2, "prediction_length": 2, "sample_rate_hz": 25., "acquisition_provenance": {}}
    controller.forecast_model = object()
    controller.inference_active = True
    controller.model_id = "Xfixture"
    controller.forecast_force_epoch = "force-epoch"
    controller.forecast_reference = {"force_zero": [1.] * 6, "effective_ns": 0}
    start = time.perf_counter_ns() - 100_000_000
    controller.forecast_prediction = {"valid": True, "status": "有效未来预测", "source_end_monotonic_ns": start,
        "forecast_wrench": [[2., 3., 4., 0., 0., 0.], [8., 9., 10., 0., 0., 0.]]}
    controller._forecast_pending_comparisons = [{"source_end_ns": start, "target_ns": start + 40_000_000,
                                                  "values": [2., 3., 4., 0., 0., 0.]}]
    try:
        before = controller.snapshot()["prediction"]
        assert before.get("comparison_ready") is not True
        controller._forecast_on_force(_wrench_frame(start + 15_000_000, 1, [30.] * 6))
        assert controller.snapshot()["prediction"].get("comparison_ready") is not True
        controller._forecast_on_force(_wrench_frame(start + 40_000_000, 2, [2.5, 3.5, 4.5, 1., 1., 1.]))
        result = controller.snapshot()["prediction"]
        assert result["comparison_ready"] is True
        assert result["wrench_pred"][:3] == [2., 3., 4.]
        assert result["wrench_truth"][:3] == [1.5, 2.5, 3.5]
        assert result["wrench_error"][:3] == [.5, .5, .5]
        assert result["comparison_force_frame_id"] == 2
        assert result["comparison_target_ns"] == start + 40_000_000
    finally:
        controller.spectral_runtime.close()


def test_timexer_snapshot_before_unloaded_reference_returns_empty_force_history(tmp_path):
    controller = _controller(tmp_path)
    controller.forecast_metadata = {"model_id": "Xfixture", "model_sha256": "b" * 64,
        "history_length": 64, "prediction_length": 8, "sample_rate_hz": 25., "acquisition_provenance": {}}
    controller.forecast_model = object()
    controller.inference_active = True
    controller.model_id = "Xfixture"
    controller.forecast_reference = None
    try:
        snapshot = controller.snapshot()
        assert snapshot["model_kind"] == "timexer_forecaster"
        assert snapshot["inference_active"] is True
        assert snapshot["test_reference"]["ready"] is False
        assert snapshot["forecast_force_history"] == []
        assert snapshot["forecast_force_zero"] is None
    finally:
        controller.spectral_runtime.close()


def test_timexer_v2_live_stream_reports_model_point_separately_from_future_force(tmp_path):
    controller = _controller(tmp_path)
    context_length, horizon = 16, 3
    output = np.arange(horizon * 6, dtype=np.float32).reshape(horizon, 6)
    logits = np.full(26, -10., dtype=np.float32)
    logits[6] = 10.
    seen = {}

    def predictor(batch):
        seen["shape"] = batch.shape
        seen["value"] = batch.copy()
        return output[None, ...], logits[None, ...]

    controller.forecast_metadata = {
        "model_id": "Xv2", "model_sha256": "a" * 64, "history_length": context_length,
        "prediction_length": horizon, "sample_rate_hz": 25., "training_options": {"max_spectrum_gap_ms": 120.},
        "normalization": {"x_mean": [0.] * 518, "x_scale": [1.] * 518,
                          "y_mean": [1.] * 6, "y_scale": [2.] * 6},
        "point_recognition": {"minimum_confidence": .6, "untrained_classes": []},
    }
    controller.forecast_model = object()
    controller._forecast_predictor = predictor
    controller._forecast_has_point_head = True
    controller.model_id = "Xv2"
    controller.inference_active = True
    controller.forecast_epoch = "optical-epoch"
    controller.forecast_force_epoch = "force-epoch"
    axis = [float(i) for i in range(512)]
    controller.forecast_reference = {"S0": [10.] * 512, "wavelength_nm": axis,
                                    "preprocessing": {}, "effective_ns": 0, "force_zero": [1.] * 6}
    try:
        for index in range(20):
            stamp = 1_000_000_000 + index * 40_000_000
            controller._forecast_on_force(_wrench_frame(stamp, index, [1. + index, 2., 3., 4., 5., 6.]))
            controller._forecast_submit_spectrum(_spectrum_frame(stamp, index, [10. + index] * 512, axis))
        deadline = time.monotonic() + 2.
        while time.monotonic() < deadline and controller.forecast_prediction.get("recognized_point_id") is None:
            time.sleep(.005)
        result = controller.forecast_prediction
        assert seen["shape"] == (1, context_length, 518)
        assert result["forecast_wrench"] == (output * 2. + 1.).tolist()
        assert result["recognized_point_id"] == "P07"
        assert result["recognized_contact"] is True and result["recognition_valid"] is True
        assert result["recognition_confidence"] > .99
        assert result["recognition_source"] == "timexer_v2_trained_history_spectrum_and_wrench"
        assert result["comparison_ready"] is False and result["formal_ready"] is False
    finally:
        controller.spectral_runtime.close()


def test_timexer_v2_untrained_winner_is_not_reported_as_valid_point(tmp_path):
    controller = _controller(tmp_path)
    logits = np.full(26, -10., dtype=np.float32)
    logits[6] = 10.
    controller.forecast_metadata = {"model_id": "Xv2", "model_sha256": "a" * 64,
        "history_length": 1, "prediction_length": 1, "sample_rate_hz": 25.,
        "normalization": {"x_mean": [0.] * 518, "x_scale": [1.] * 518,
                          "y_mean": [0.] * 6, "y_scale": [1.] * 6},
        "point_recognition": {"minimum_confidence": .6, "untrained_classes": ["P07"]}}
    controller.forecast_model = object()
    controller._forecast_predictor = lambda batch: (np.zeros((1, 1, 6)), logits[None, ...])
    controller.forecast_reference = {"force_zero": [0.] * 6}
    controller._forecast_force_frames = [_wrench_frame(100, 1, [0.] * 6) | {"stamp": 100, "values": [0.] * 6}]
    controller.forecast_frames = [{"stamp": 100, "frame_id": 1, "delta": [0.] * 512}]
    controller.inference_active = True
    controller.forecast_generation = 1
    try:
        controller._forecast_try_predict()
        deadline = time.monotonic() + 2.
        while time.monotonic() < deadline and controller.forecast_prediction.get("status") != "有效未来预测":
            time.sleep(.005)
        result = controller.forecast_prediction
        assert result["recognition_status"] == "点位类别未参与训练"
        assert result["recognition_valid"] is False
        assert result["recognized_point_id"] is None
    finally:
        controller.spectral_runtime.close()


def test_timexer_v1_single_head_stream_remains_force_only(tmp_path):
    controller = _controller(tmp_path)
    context_length, horizon = 2, 1
    output = np.ones((1, horizon, 6), dtype=np.float32)
    controller.forecast_metadata = {
        "model_id": "Xv1", "model_sha256": "c" * 64, "history_length": context_length,
        "prediction_length": horizon, "sample_rate_hz": 25.,
        "training_options": {"max_spectrum_gap_ms": 120.},
        "normalization": {"x_mean": [0.] * 518, "x_scale": [1.] * 518,
                          "y_mean": [0.] * 6, "y_scale": [1.] * 6},
    }
    controller.forecast_model = object()
    controller._forecast_predictor = lambda batch: output
    controller._forecast_has_point_head = False
    controller.inference_active = True
    controller.model_id = "Xv1"
    controller.forecast_generation = 1
    controller.forecast_reference = {"force_zero": [0.] * 6}
    controller._forecast_force_frames = [_wrench_frame(1, 1, [0.] * 6) | {"stamp": 1, "values": [0.] * 6,
        "epoch": "force-epoch"}, _wrench_frame(2, 2, [0.] * 6) | {"stamp": 2, "values": [0.] * 6,
        "epoch": "force-epoch"}]
    controller.forecast_frames = [{"stamp": 1, "frame_id": 1, "delta": [0.] * 512},
                                  {"stamp": 2, "frame_id": 2, "delta": [0.] * 512}]
    try:
        controller._forecast_try_predict()
        deadline = time.monotonic() + 2.
        while time.monotonic() < deadline and controller.forecast_prediction.get("status") != "有效未来预测":
            time.sleep(.005)
        assert controller.forecast_prediction["forecast_wrench"] == output[0].tolist()
        assert controller.forecast_prediction["recognition_has_head"] is False
        assert controller.forecast_prediction["recognized_point_id"] is None
    finally:
        controller.spectral_runtime.close()



def test_timexer_v1_single_head_stream_remains_force_only(tmp_path):
    controller = _controller(tmp_path)
    controller.forecast_metadata = {
        "model_id": "Xv1", "model_sha256": "c" * 64, "history_length": 2,
        "prediction_length": 1, "sample_rate_hz": 25.,
        "training_options": {"max_spectrum_gap_ms": 120.},
        "normalization": {"x_mean": [0.] * 518, "x_scale": [1.] * 518,
                          "y_mean": [0.] * 6, "y_scale": [1.] * 6},
    }
    controller.forecast_model = object()
    controller._forecast_predictor = lambda batch: np.ones((1, 1, 6), dtype=np.float32)
    controller._forecast_has_point_head = False
    controller.inference_active = True
    controller.model_id = "Xv1"
    controller.forecast_generation = 1
    controller.forecast_reference = {"force_zero": [0.] * 6}
    controller._forecast_force_frames = [
        {"stamp": stamp, "epoch": "force-epoch", "values": [0.] * 6, "frame_id": index}
        for index, stamp in enumerate((1, 2))]
    controller.forecast_frames = [{"stamp": stamp, "frame_id": index, "delta": [0.] * 512}
                                  for index, stamp in enumerate((1, 2))]
    try:
        controller._forecast_try_predict()
        deadline = time.monotonic() + 2.
        while time.monotonic() < deadline and controller.forecast_prediction.get("status") != "有效未来预测":
            time.sleep(.005)
        prediction = controller.forecast_prediction
        assert prediction["recognition_has_head"] is False
        assert prediction["recognized_point_id"] is None
        assert "不含识别头" in prediction["recognition_status"]
    finally:
        controller.spectral_runtime.close()
    controller = _controller(tmp_path)
    controller.forecast_metadata = {"history_length": 16, "training_options": {"max_spectrum_gap_ms": 120.}}
    controller.forecast_model = object()
    controller.inference_active = True
    controller.forecast_force_epoch = "force-epoch"
    controller.forecast_reference = {"effective_ns": 0, "force_zero": [0.] * 6}
    controller.forecast_frames = [{"stamp": 1, "frame_id": 1}]
    try:
        controller._forecast_on_force(_wrench_frame(100, 100, [0.] * 6))
        controller._forecast_on_force(_wrench_frame(60_000_101, 60_000_101, [0.] * 6))
        assert [row["stamp"] for row in controller._forecast_force_frames] == [60_000_101]
        assert controller.forecast_frames == []
        assert "间断" in controller.forecast_prediction["reason"]
    finally:
        controller.spectral_runtime.close()
