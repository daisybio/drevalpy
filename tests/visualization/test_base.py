"""Tests for the plot interface (:mod:`drevalpy.visualization.base`)."""

from __future__ import annotations

import base64
import sys
import types

import plotly.graph_objects as go
import pytest
from matplotlib.figure import Figure

from drevalpy.errors import DrEvalError
from drevalpy.visualization.base import (
    Plot,
    save_png,
    show,
)

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _figure() -> Figure:
    figure = Figure(figsize=(1, 1))
    figure.add_subplot().plot([0, 1], [0, 1])
    return figure


class _StubImagePlot(Plot):
    name = "stub_image"

    def __init__(self) -> None:
        self.drawn: list[object] = []

    def figure(self, result: object) -> Figure:
        self.drawn.append(result)
        return _figure()


class _RecordingFigure:
    """Stands in for a Plotly figure: anything that is not a Matplotlib figure."""

    def __init__(self) -> None:
        self.written: list[str] = []
        self.shown = 0

    def write_image(self, path: str) -> None:
        self.written.append(path)

    def show(self) -> None:
        self.shown += 1


class _StubPlotlyPlot(Plot):
    name = "stub_plotly"

    def __init__(self) -> None:
        self.last = _RecordingFigure()

    def figure(self, result: object) -> _RecordingFigure:
        return self.last


@pytest.fixture
def displayed(monkeypatch: pytest.MonkeyPatch) -> list:
    """Install a recording ``IPython.display.display`` replacing every real ``IPython*`` entry.

    The stub needs ``version_info`` and ``get_ipython`` because matplotlib probes them once per process
    when the first canvas is created.
    """
    recorded: list = []
    ipython = types.ModuleType("IPython")
    display_mod = types.ModuleType("IPython.display")
    display_mod.display = recorded.append  # type: ignore[attr-defined]
    ipython.display = display_mod  # type: ignore[attr-defined]
    ipython.version_info = (9, 15, 0, "")  # type: ignore[attr-defined]
    ipython.get_ipython = lambda: None  # type: ignore[attr-defined]
    for name in [n for n in sys.modules if n == "IPython" or n.startswith("IPython.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "IPython", ipython)
    monkeypatch.setitem(sys.modules, "IPython.display", display_mod)
    return recorded


def _decoded_png(content: str) -> bytes:
    return base64.b64decode(content.split("base64,", 1)[1].split('"', 1)[0])


class TestPlotContract:
    def test_default_sections_embed_the_figure_as_one_png_named_after_the_plot(self):
        plot = _StubImagePlot()
        result = object()

        (section,) = plot.sections(result)

        assert plot.drawn == [result]
        assert (section.name, section.anchor, section.plot) == ("stub_image", "stub_image", None)
        assert _decoded_png(section.content).startswith(PNG_MAGIC)


class _StubPlotlyFigurePlot(Plot):
    name = "stub_plotly_figure"

    def __init__(self, figure: go.Figure) -> None:
        self._figure = figure

    def figure(self, result: object) -> go.Figure:
        return self._figure


def test_default_sections_embed_a_plotly_figure_as_html_and_skip_one_without_traces():
    figure = go.Figure(go.Scatter(x=[0, 1], y=[1, 2]))

    (section,) = _StubPlotlyFigurePlot(figure).sections(None)

    assert (section.name, section.anchor, section.plot) == ("stub_plotly_figure", "stub_plotly_figure", None)
    assert section.content is not None
    assert '<div id="stub_plotly_figure_div"' in section.content
    assert "Plotly.newPlot(" in section.content
    assert "plotly.min.js" not in section.content
    assert "<html" not in section.content
    assert '"x":[0,1]' in section.content
    assert _StubPlotlyFigurePlot(go.Figure()).sections(None) == []


class TestMatplotlibRendering:
    def test_save_png_writes_a_png_file_from_a_string_path(self, tmp_path):
        out = tmp_path / "out.png"

        save_png(_StubImagePlot(), None, str(out))

        assert out.read_bytes().startswith(PNG_MAGIC)

    def test_show_draws_the_result_and_hands_the_figure_to_ipython_display(self, displayed):
        plot = _StubImagePlot()

        show(plot, "result")

        assert plot.drawn == ["result"]
        assert len(displayed) == 1
        assert isinstance(displayed[0], Figure)


class TestPlotlyRendering:
    def test_save_png_writes_with_a_string_path_and_show_delegates_to_the_figure(self, tmp_path, monkeypatch):
        monkeypatch.setattr("drevalpy.visualization.base.plotly_png_supported", lambda: True)
        plot = _StubPlotlyPlot()

        save_png(plot, None, tmp_path / "out.png")
        show(plot, None)

        assert plot.last.written == [str(tmp_path / "out.png")]
        assert plot.last.shown == 1

    def test_save_png_raises_where_plotly_cannot_render_png(self, tmp_path, monkeypatch):
        monkeypatch.setattr("drevalpy.visualization.base.plotly_png_supported", lambda: False)
        plot = _StubPlotlyPlot()

        with pytest.raises(DrEvalError, match="not supported on Windows"):
            save_png(plot, None, tmp_path / "out.png")
        assert plot.last.written == []
