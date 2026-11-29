import asyncio
import io
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from hackathon import observe
from hackathon.scene_graph import SceneGraph


def jpeg() -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (64, 48)).save(out, "JPEG")
    return out.getvalue()


async def forever(*_: object, **__: object) -> None:
    await asyncio.Event().wait()


def test_stopping_an_observe_stops_its_gemini_calls_and_the_move_home(
    tmp_path: Path,
) -> None:
    async def run() -> set[asyncio.Task]:
        done = SimpleNamespace(completed=True)
        hand = SimpleNamespace(move_to_joints=lambda *a, **k: asyncio.sleep(0, done))
        arm = SimpleNamespace(
            state=lambda: asyncio.sleep(0, SimpleNamespace(measured_joints=[0.0] * 6))
        )
        station = SimpleNamespace(
            camera_names=lambda: asyncio.sleep(0, ["sim_wrist"]),
            camera_jpeg=lambda name: asyncio.sleep(0, SimpleNamespace(jpeg=jpeg())),
            arm=lambda name: arm,
        )
        context = SimpleNamespace(
            station=station,
            gemini=SimpleNamespace(generate=forever),
            record=tmp_path,
            lease=SimpleNamespace(arm=lambda name: hand),
        )
        observe.SETTLE_SECONDS = 0.0
        looking = asyncio.create_task(
            observe.observe(context, SceneGraph([]), home=lambda: forever())
        )
        await asyncio.sleep(0.2)  # the frames are taken, Gemini and home hang
        looking.cancel()
        await asyncio.gather(looking, return_exceptions=True)
        await asyncio.sleep(0)
        return {t for t in asyncio.all_tasks() if t is not asyncio.current_task()}

    assert asyncio.run(run()) == set()
