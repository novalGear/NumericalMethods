from matplotlib.path import Path

from Integration.artifacts import _axes, _plot


def test_log_plot_keeps_gaps_in_grid_order():
    fig, ((ax,),) = _axes("Log plot", 1, 1, size=(4, 3))
    _plot(ax, [(8, 1), (4, 0), (2, 0.5), (None, 1), (1, 0.25), (0.5, 0.125)])
    segments = list(ax.lines[0].get_path().iter_segments())
    assert [code for _, code in segments] == [Path.MOVETO, Path.MOVETO, Path.MOVETO, Path.LINETO]
    assert [tuple(point) for point, _ in segments] == [
        (8, 1), (2, 0.5), (1, 0.25), (0.5, 0.125),
    ]
    fig.canvas.draw()
