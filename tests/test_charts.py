import pytest

pytest.importorskip("matplotlib")

from soloist.bench.charts import STYLE, gate_chart, plt, team_chart  # noqa: E402


def _summary(models):
    return {
        "models": models,
        "matched": [
            {
                "setup": "team",
                "model": m,
                "family": f,
                "low": -0.2,
                "difference": -0.1,
                "high": 0.0,
            }
            for m in models
            for f in ("bundle", "all")
        ],
        "gate": {
            "curves": {
                "full": [
                    {"cost": c, "accuracy": 0.5, "low": 0.4, "high": 0.6} for c in (0.4, 3.0, 11.0)
                ]
            },
            "fixed": {
                f"{m}/solo": {"cost": 0.4 * 3**i, "accuracy": 0.4 + 0.1 * i}
                for i, m in enumerate(models)
            },
        },
    }


def test_charts_handle_all_four_model_sizes(tmp_path):
    summary = _summary(["qwen3.5-0.8b", "qwen3.5-2b", "qwen3.5-4b", "qwen3.5-9b"])
    with plt.rc_context(STYLE):
        team_chart(summary, tmp_path / "team.svg")
        gate_chart(summary, tmp_path / "gate.svg")
    assert (tmp_path / "team.svg").stat().st_size > 1000
    assert (tmp_path / "gate.svg").stat().st_size > 1000


def test_too_many_models_is_a_clear_error(tmp_path):
    with pytest.raises(ValueError, match="4 models"):
        team_chart(_summary(list("abcde")), tmp_path / "team.svg")
