"""One thread owns every GL context and renders scene cameras to JPEG on request."""

import io
import queue
import threading
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass

import mujoco
from PIL import Image

JPEG_QUALITY = 90
RENDER_TIMEOUT_SECONDS = 10.0


@dataclass(frozen=True)
class _Request:
    camera: str
    width: int
    height: int
    preview: bool
    result: Future[bytes]


class RenderWorker:
    """Render named scene cameras from snapshots of the live data."""

    def __init__(
        self, model: mujoco.MjModel, snapshot: Callable[[], mujoco.MjData]
    ) -> None:
        self._model = model
        self._snapshot = snapshot
        self._requests: queue.Queue[_Request | None] = queue.Queue()
        self._thread = threading.Thread(target=self._run, name="render", daemon=True)
        self._thread.start()

    def jpeg(
        self, camera: str, width: int, height: int, *, preview: bool = False
    ) -> bytes:
        """Render one frame. Preview skips shadows, reflections and antialiasing."""
        result: Future[bytes] = Future()
        self._requests.put(_Request(camera, width, height, preview, result))
        return result.result(timeout=RENDER_TIMEOUT_SECONDS)

    def close(self) -> None:
        self._requests.put(None)

    def _run(self) -> None:
        renderers: dict[tuple[int, int, bool], mujoco.Renderer] = {}
        try:
            while (request := self._requests.get()) is not None:
                if not request.result.set_running_or_notify_cancel():
                    continue
                try:
                    key = (request.width, request.height, request.preview)
                    if key not in renderers:
                        renderers[key] = self._renderer(*key)
                    request.result.set_result(
                        self._render(renderers[key], request.camera)
                    )
                except Exception as error:
                    request.result.set_exception(error)
        finally:
            for renderer in renderers.values():
                renderer.close()

    def _renderer(self, width: int, height: int, preview: bool) -> mujoco.Renderer:
        if not preview:
            return mujoco.Renderer(self._model, height=height, width=width)
        quality = self._model.vis.quality
        samples, quality.offsamples = quality.offsamples, 0
        try:
            renderer = mujoco.Renderer(self._model, height=height, width=width)
        finally:
            quality.offsamples = samples
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
        return renderer

    def _render(self, renderer: mujoco.Renderer, camera: str) -> bytes:
        renderer.update_scene(self._snapshot(), camera=camera)
        buffer = io.BytesIO()
        Image.fromarray(renderer.render()).save(
            buffer, format="JPEG", quality=JPEG_QUALITY
        )
        return buffer.getvalue()
