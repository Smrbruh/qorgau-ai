"""CLI wiring: advertised commands must exist, return sane exit codes and fail loudly."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from qorgau.cli import build_parser, main


def test_parser_exposes_every_advertised_command():
    parser = build_parser()
    subparsers = next(action for action in parser._actions if action.dest == "command")
    assert {
        "doctor",
        "models",
        "run",
        "benchmark",
        "validate-zones",
        "analyze-tracks",
        "benchmark-intelligence",
    } <= set(subparsers.choices)


def test_doctor_json_is_machine_readable(capsys):
    assert main(["doctor", "--json", "--log-level", "ERROR"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["qorgau_version"]
    assert "providers" in payload["checks"]
    assert "weights" in payload["checks"]


def test_models_lists_the_manifest(capsys):
    assert main(["models", "--log-level", "ERROR"]) == 0
    output = capsys.readouterr().out
    assert "yolox_nano" in output
    assert "Apache-2.0" in output


def test_models_rejects_unknown_model(capsys):
    assert main(["models", "--download", "not_a_model", "--log-level", "ERROR"]) == 1
    assert "not in" in capsys.readouterr().err


def test_run_with_missing_weights_fails_with_instructions(tmp_path, synthetic_clip, capsys):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump({"model": {"path": str(tmp_path / "absent.onnx")}}), encoding="utf-8"
    )
    clip = synthetic_clip(frames=3)
    code = main(
        [
            "run",
            "--source",
            str(clip),
            "--config",
            str(config_path),
            "--max-frames",
            "1",
            "--log-level",
            "ERROR",
        ]
    )
    assert code == 1
    stderr = capsys.readouterr().err
    assert "model weights not found" in stderr
    assert "download_models.py" in stderr


def test_run_with_invalid_config_reports_the_field(tmp_path, capsys):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump({"tracker": {"max_lost_frames": 0}}), encoding="utf-8")
    code = main(["run", "--source", "whatever.mp4", "--config", str(config_path)])
    assert code == 1
    assert "max_lost_frames" in capsys.readouterr().err


def test_run_rejects_unauthorized_network_source(capsys):
    code = main(
        [
            "run",
            "--source",
            "rtsp://operator:supersecret@camera.invalid/live",
            "--log-level",
            "ERROR",
        ]
    )
    assert code == 1
    stderr = capsys.readouterr().err
    assert "explicit authorization" in stderr
    assert "supersecret" not in stderr
    assert "***" in stderr


def test_benchmark_rejects_a_missing_source(tmp_path, capsys):
    out = tmp_path / "bench.json"
    code = main(
        [
            "benchmark",
            "--source",
            str(tmp_path / "nope.mp4"),
            "--frames",
            "1",
            "--output",
            str(out),
            "--log-level",
            "ERROR",
        ]
    )
    assert code == 1
    assert "not found" in capsys.readouterr().err
    assert not Path(out).exists()
