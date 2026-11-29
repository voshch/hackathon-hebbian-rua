from hackathon.observe import unique as _unique
from hackathon.scene_graph import Item


def test_one_item_seen_from_two_views_is_kept_once() -> None:
    plate = Item("", "dish", 0.207, 0.024, 0.008)
    as_bowl = Item("", "bowl", 0.207, 0.022, 0.008, variant="shallow")
    fork = Item("", "fork", 0.27, 0.10, 0.008)
    spoon = Item("", "spoon", 0.27, 0.20, 0.008)
    kept = _unique([(as_bowl, 200.0), (plate, 50.0), (fork, 10.0), (spoon, 300.0)])
    assert [item.kind for item in kept] == ["fork", "dish", "spoon"]
