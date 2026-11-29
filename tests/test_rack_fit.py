import math

import pytest

from hackathon.observe import fit_rack

LOOP_1 = (0.23, -0.14)
STEP = (0.0, -0.029)  # slots run along -y, 29 mm apart


def centre(number: int, dx: float = 0.0, dy: float = 0.0) -> tuple[float, float]:
    return (
        LOOP_1[0] + (number - 1) * STEP[0] + dx,
        LOOP_1[1] + (number - 1) * STEP[1] + dy,
    )


def test_frames_that_each_see_part_of_the_rack_place_it_together() -> None:
    first_frame = [(1, centre(1, 0.002)), (2, centre(2, -0.001)), (3, centre(3))]
    second_frame = [(4, centre(4, 0.0, 0.002)), (5, centre(5)), (6, centre(6, -0.002))]
    fitted = fit_rack(first_frame + second_frame)
    assert fitted is not None
    origin, step, spread = fitted
    assert origin == pytest.approx(LOOP_1, abs=0.003)
    assert math.hypot(*step) == pytest.approx(0.029, abs=0.001)
    assert math.degrees(math.atan2(step[1], step[0])) == pytest.approx(-90, abs=3)
    assert spread < 0.003


def test_one_loop_is_not_enough() -> None:
    assert fit_rack([(2, centre(2)), (2, centre(2, 0.001))]) is None
