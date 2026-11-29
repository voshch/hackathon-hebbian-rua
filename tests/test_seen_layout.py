import pytest

from hackathon import real_rack
from hackathon.observe import _on_mat, seen_layout
from hackathon.scene_graph import Item, SceneGraph


def test_the_caddy_and_the_mat_go_where_the_frames_saw_them() -> None:
    rim = [(0.20, 0.10), (0.24, 0.10), (0.20, 0.13), (0.24, 0.13)]
    mat_corners = [(0.15, 0.05), (0.40, 0.05), (0.15, 0.35)]  # one corner out of view
    caddy, mat = seen_layout(rim, mat_corners, (0, -1))  # slots run along -y
    assert (caddy.name, caddy.group) == ("rack.caddy", "caddy")
    assert (caddy.x, caddy.y) == pytest.approx((0.22, 0.115))
    along, across = real_rack.CADDY
    assert (caddy.size_x, caddy.size_y) == pytest.approx((across, along))
    assert (mat.name, mat.group) == ("mat", "tray")
    assert (mat.x, mat.y, mat.size_x, mat.size_y) == pytest.approx(
        (0.275, 0.20, 0.25, 0.30)
    )


def test_nothing_seen_changes_nothing() -> None:
    assert seen_layout([], [(0.2, 0.2)], (1, 0)) == []


def test_once_the_mat_is_seen_only_things_on_it_count() -> None:
    (mat,) = seen_layout([], [(0.15, 0.05), (0.40, 0.35)], (1, 0))
    on_it, can_beside = (
        Item("", "fork", 0.30, 0.20, 0.0),
        Item("", "cup", 0.50, 0.20, 0.0),
    )
    assert _on_mat(SceneGraph([]), can_beside)  # no mat seen yet: nothing is filtered
    graph = SceneGraph([mat])
    assert _on_mat(graph, on_it)
    assert not _on_mat(graph, can_beside)
