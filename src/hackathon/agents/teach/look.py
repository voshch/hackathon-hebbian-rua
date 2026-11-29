"""The wrist camera."""

from datetime import datetime

from hackathon.agent import Context


class Wrist:
    def __init__(self, context: Context) -> None:
        self._context = context
        self._name: str | None = None

    async def camera(self) -> str:
        if self._name is None:
            names = await self._context.station.camera_names()
            wrist = [name for name in names if name.endswith("wrist")]
            if not wrist:
                raise RuntimeError(f"no wrist camera, the station has {names}")
            self._name = wrist[0]
        return self._name

    async def frame(self, save: str = "") -> bytes:
        """The latest wrist JPEG, also written to the run record under save."""
        jpeg = (await self._context.station.camera_jpeg(await self.camera())).jpeg
        if save:
            stamp = datetime.now().strftime("%H%M%S")
            (self._context.record / f"{stamp}-{save}.jpg").write_bytes(jpeg)
        return jpeg
