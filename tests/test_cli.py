import json

from grok_agent_arena.cli import main
from grok_agent_arena.dashboard import render_dashboard


def test_demo_writes_a_report_and_dashboard(tmp_path, capsys):
    out = tmp_path / "demo"
    code = main(["demo", "--out", str(out)])
    assert code == 0
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    html = (out / "dashboard.html").read_text(encoding="utf-8")
    assert report["mode"] == "offline"
    assert report["routing"]["balanced"]["chosen"] == "grok-4-fast"
    assert report["routing"]["quality"]["chosen"] == "grok-4"
    assert report["routing"]["frugal"]["chosen"] == "grok-3-mini"
    assert "score(m)" in html
    assert "Offline demo" in html
    assert "grok-4-fast" in html
    assert "<script>alert" not in html
    printed = capsys.readouterr().out
    assert "grok-4-fast" in printed
    assert "dashboard" in printed


def test_route_presets_categories_and_constraints(tmp_path, capsys):
    out = tmp_path / "demo"
    assert main(["demo", "--out", str(out)]) == 0
    capsys.readouterr()
    report = str(out / "report.json")

    assert main(["route", "--report", report, "--preset", "frugal"]) == 0
    assert "grok-3-mini" in capsys.readouterr().out

    assert main(["route", "--report", report, "--preset", "quality"]) == 0
    assert "chosen grok-4  " in capsys.readouterr().out

    assert (
        main(
            [
                "route",
                "--report",
                report,
                "--quality",
                "0.85",
                "--cost",
                "0.10",
                "--latency",
                "0.05",
            ]
        )
        == 0
    )
    assert "chosen grok-4  " in capsys.readouterr().out

    assert (
        main(["route", "--report", report, "--preset", "balanced", "--category", "extraction"]) == 0
    )
    assert "chosen grok-3-mini" in capsys.readouterr().out

    assert main(["route", "--report", report, "--preset", "balanced", "--min-pass-rate", "1"]) == 0
    frugal_out = capsys.readouterr().out
    assert "chosen grok-4  " in frugal_out
    assert "rejected grok-4-fast" in frugal_out
    assert "rejected grok-3-mini" in frugal_out


def test_route_rejects_mixed_weight_flags(tmp_path, capsys):
    out = tmp_path / "demo"
    assert main(["demo", "--out", str(out)]) == 0
    capsys.readouterr()
    code = main(
        [
            "route",
            "--report",
            str(out / "report.json"),
            "--preset",
            "frugal",
            "--quality",
            "1",
            "--cost",
            "0",
            "--latency",
            "0",
        ]
    )
    assert code == 1
    assert "not both" in capsys.readouterr().err

    code = main(["route", "--report", str(out / "report.json"), "--category", "nope"])
    assert code == 1
    assert "unknown category" in capsys.readouterr().err


def test_offline_eval_and_missing_key(tmp_path, monkeypatch, capsys):
    out = tmp_path / "partial"
    code = main(
        [
            "eval",
            "--bundled-tasks",
            "--offline",
            "--models",
            "grok-4,grok-3-mini",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert report["models"] == ["grok-4", "grok-3-mini"]
    assert report["mode"] == "offline"
    capsys.readouterr()

    code = main(
        [
            "eval",
            "--bundled-tasks",
            "--offline",
            "--models",
            "missing-model",
            "--out",
            str(tmp_path / "bad"),
        ]
    )
    assert code == 1
    assert "missing scripted" in capsys.readouterr().err

    for name in ("ARENA_API_KEY", "XAI_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    code = main(["eval", "--bundled-tasks", "--models", "grok-4", "--out", str(tmp_path / "live")])
    assert code == 1
    assert "no API key" in capsys.readouterr().err
    assert not (tmp_path / "live").exists()


def test_dashboard_escapes_untrusted_text(tmp_path):
    out = tmp_path / "demo"
    assert main(["demo", "--out", str(out)]) == 0
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    report["tasks"][0]["title"] = '<img src=x onerror="alert(1)">'
    report["models"][0] = "<b>injected</b>"
    report["trials"][0]["model"] = "<b>injected</b>"
    report["trials"][0]["response_text"] = "<script>alert(1)</script>"
    html = render_dashboard(report)
    assert "<img" not in html
    assert "<script>alert" not in html
    assert "<b>injected</b>" not in html
    assert "&lt;img" in html
    assert "&lt;script&gt;alert" in html
    rebuilt = tmp_path / "again.html"
    code = main(["dashboard", "--report", str(out / "report.json"), "--out", str(rebuilt)])
    assert code == 0
    assert rebuilt.exists()
