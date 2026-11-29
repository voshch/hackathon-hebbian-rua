"""RUA plant socket client: JSON lines over the station's per-arm Unix socket."""

import socket
import time
from pathlib import Path
from types import TracebackType
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, StrictFloat

PROTOCOL_VERSION = 1
SOCKET_POLL_SECONDS = 0.05


class _Message(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SimState(_Message):
    """Measured arm state, arm joints first and the gripper separate."""

    positions: list[StrictFloat]
    velocities: list[StrictFloat]
    efforts: list[StrictFloat]
    gripper_angle: StrictFloat | None = None


class SimStep(_Message):
    """One control cycle from the station."""

    positions: list[StrictFloat]
    gripper_angle: StrictFloat | None = None
    seconds: StrictFloat
    powered: bool


class SimHello(_Message):
    """First line the simulator sends."""

    protocol_version: int = Field(ge=0)
    joint_names: list[str]
    state: SimState


class PlantDisconnected(ConnectionError):
    """The station closed its plant connection."""


class PlantConnection:
    """One arm's plant connection to a RUA station."""

    def __init__(self, stream: socket.socket) -> None:
        self._stream = stream
        self._lines = stream.makefile("rwb")

    @classmethod
    def connect(
        cls, work_directory: Path, arm: str, *, timeout_seconds: float = 60.0
    ) -> Self:
        """Connect to `<work_directory>/<arm>.plant.sock`, waiting for the station."""
        path = work_directory / f"{arm}.plant.sock"
        deadline = time.monotonic() + timeout_seconds
        while True:
            stream = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                stream.connect(str(path))
                return cls(stream)
            except OSError as error:
                stream.close()
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"No station is listening at {path}") from error
                time.sleep(SOCKET_POLL_SECONDS)

    def send_hello(self, joint_names: list[str], state: SimState) -> None:
        self._write(
            SimHello(
                protocol_version=PROTOCOL_VERSION, joint_names=joint_names, state=state
            )
        )

    def read_step(self) -> SimStep:
        try:
            line = self._lines.readline()
        except ConnectionResetError as error:
            raise PlantDisconnected("The station reset the plant connection") from error
        if not line:
            raise PlantDisconnected("The station closed the plant connection")
        return SimStep.model_validate_json(line)

    def send_state(self, state: SimState) -> None:
        self._write(state)

    def _write(self, message: _Message) -> None:
        self._lines.write(message.model_dump_json(exclude_none=True).encode() + b"\n")
        self._lines.flush()

    def close(self) -> None:
        try:
            self._lines.close()
        finally:
            self._stream.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()
