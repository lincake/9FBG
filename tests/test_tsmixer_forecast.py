import pytest


def _forecast_fixture_windows(count=10):
    return [{"trial_id": "trial-1", "group_id": "group-1", "stream_epoch": "epoch-1",
             "stamp": index * 40_000_000, "frame_ids": list(range(index, index + 16)),
             "sync": {"valid": True}}
            for index in range(count)]


def test_forecast_window_scan_keeps_only_contiguous_sequences():
    from ninefbg.spectral_training import _forecast_window_refs

    data = {"windows": _forecast_fixture_windows(), "wrench_mask": [True] * 10}
    progress = []

    refs, identities, rejected_gap = _forecast_window_refs(
        data, 3, 2, 120, progress=lambda done, total: progress.append((done, total)))

    assert [start for _indices, start in refs] == list(range(6))
    assert identities[0] == {"trial_id": "trial-1", "group_id": "group-1", "first_frame": 15,
                              "input_end": 17, "target_end": 19}
    assert rejected_gap == 0
    assert progress == [(6, 6)]


def test_forecast_window_scan_rejects_gaps_and_frame_breaks():
    from ninefbg.spectral_training import _forecast_window_refs

    windows = _forecast_fixture_windows()
    for row in windows[4:]:
        row["stamp"] += 1_000_000_000
    data = {"windows": windows, "wrench_mask": [True] * len(windows)}
    refs, _identities, rejected_gap = _forecast_window_refs(data, 3, 2, 120)
    assert len(refs) == 2
    assert rejected_gap == 4

    windows = _forecast_fixture_windows()
    windows[4]["frame_ids"][-2] = 999
    data = {"windows": windows, "wrench_mask": [True] * len(windows)}
    refs, _identities, rejected_gap = _forecast_window_refs(data, 3, 2, 120)
    assert len(refs) == 2
    assert rejected_gap == 0


def test_forecast_training_point_coverage_uses_labels_not_window_indices():
    from ninefbg.spectral_training import _forecast_training_point_labels

    point_labels = [-1] * 100
    point_labels[42] = 12
    point_labels[63] = 4
    window_refs = [(list(range(40, 50)), 0), (list(range(60, 70)), 1)]

    assert _forecast_training_point_labels(window_refs, [0, 1], point_labels, context=3) == [12, 4]


def test_existing_tsmixer_coverage_is_reconciled_from_verified_train_confusion_matrix():
    from ninefbg.analysis import _repair_tsmixer_point_coverage

    labels = [f"P{index:02d}" for index in range(1, 26)] + ["NO_CONTACT"]
    matrix = [[0] * 26 for _ in range(26)]
    matrix[12][12] = 609
    matrix[3][12] = 4
    all_untrained = list(labels)
    metadata = {
        "point_recognition": {"class_count": 26, "label_order": labels,
                              "untrained_classes": all_untrained.copy()},
        "evaluation": {
            "train": {"point_recognition": {"confusion_matrix": matrix,
                                               "untrained_classes": all_untrained.copy()}},
            "validation": {"point_recognition": {"untrained_classes": all_untrained.copy()}},
        },
    }

    assert _repair_tsmixer_point_coverage(metadata)
    expected = [label for index, label in enumerate(labels) if index not in {3, 12}]
    assert metadata["point_recognition"]["untrained_classes"] == expected
    assert metadata["evaluation"]["train"]["point_recognition"]["untrained_classes"] == expected
    assert metadata["evaluation"]["validation"]["point_recognition"]["untrained_classes"] == expected


def test_tsmixer_training_options_are_bounded():
    from ninefbg.spectral_training import checked_options

    options = checked_options({"method": "tsmixer_forecast"})
    assert options["mixer_dim"] == 64 and options["mixer_layers"] == 2
    assert options["context_length"] == 64 and options["prediction_length"] == 8
    with pytest.raises(ValueError):
        checked_options({"method": "tsmixer_forecast", "mixer_layers": 0})
    with pytest.raises(ValueError):
        checked_options({"method": "tsmixer_forecast", "patch_length": 8})
    with pytest.raises(ValueError):
        checked_options({"method": "tsmixer_forecast", "dropout": "0.1"})


def test_tsmixer_model_manifest_is_hash_verified_and_listable(tmp_path):
    import hashlib
    import json

    from ninefbg.model_history import ModelHistory, _describe, model_path
    from ninefbg.spectral_model import canonical_digest
    from ninefbg.spectral_training import checked_options

    model_id = "Tfixture"
    model_dir = tmp_path / "tsmixer_models" / model_id
    model_dir.mkdir(parents=True)
    options = checked_options({"method": "tsmixer_forecast"})
    architecture = {key: options[key] for key in (
        "context_length", "prediction_length", "mixer_dim", "mixer_layers", "dropout")}
    architecture["position_head"] = True
    weight_bytes = b"generated TSMixer fixture weights"
    (model_dir / "weights.pt").write_bytes(weight_bytes)
    metadata = {
        "schema": "9fbg_tsmixer_forecast_v1", "model_kind": "tsmixer_forecaster",
        "method": "tsmixer_forecast", "model_id": model_id, "formal_ready": False,
        "license": "MIT", "created_utc": "2026-12-11T00:00:00+00:00",
        "architecture": architecture, "training_options": options,
        "weights_sha256": hashlib.sha256(weight_bytes).hexdigest(),
    }
    metadata["model_sha256"] = canonical_digest(metadata)
    (model_dir / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")

    description = _describe(tmp_path, model_id, model_dir, verify_weights=True)
    assert description["model_kind"] == "tsmixer_forecaster"
    assert description["method"] == "tsmixer_forecast"
    assert description["model_sha256"] == metadata["model_sha256"]
    assert model_path(tmp_path, model_id) == model_dir
    history = ModelHistory(tmp_path)
    assert history.snapshot()["models"][0]["loadable"]
    assert history.delete([model_id])["deleted_ids"] == [model_id]
    assert history.restore([model_id])["restored_ids"] == [model_id]
    assert model_path(tmp_path, model_id) == model_dir


def test_tsmixer_forecast_shapes_and_gradients():
    torch = pytest.importorskip("torch")
    from ninefbg.tsmixer_model import build_network

    config = {"context_length": 16, "prediction_length": 4, "mixer_dim": 32,
              "mixer_layers": 2, "dropout": 0.1, "position_head": True}
    network = build_network(config)
    wrench, points = network(torch.randn(2, 16, 518))
    assert wrench.shape == (2, 4, 6)
    assert points.shape == (2, 26)
    assert torch.isfinite(wrench).all() and torch.isfinite(points).all()
    (wrench.square().mean() + points.square().mean()).backward()
    assert any(parameter.grad is not None and torch.isfinite(parameter.grad).all()
               for parameter in network.parameters())


def test_tsmixer_rejects_incompatible_input_shape():
    torch = pytest.importorskip("torch")
    from ninefbg.tsmixer_model import build_network

    network = build_network({"context_length": 16, "prediction_length": 4, "mixer_dim": 16,
                             "mixer_layers": 1, "dropout": 0.0})
    with pytest.raises(ValueError, match="518"):
        network(torch.randn(1, 15, 518))
