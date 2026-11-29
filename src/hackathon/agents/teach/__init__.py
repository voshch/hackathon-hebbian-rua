from hackathon.agents.teach.agent import Teach

# Do not set Agent.cameras here. Requiring sim_top/sim_wrist on the lease
# interlocks all motion when a frame is briefly late (EGL / mj_copyData races).
# Simple/Teach still read cameras via station.camera_names() for observe.
AGENT = Teach

__all__ = ["AGENT"]
