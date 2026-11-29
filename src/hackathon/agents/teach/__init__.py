from hackathon.agents.teach.agent import Teach

# AGENT = Teach

class TeachWithSimCameras(Teach):
    cameras = ("sim_top", "sim_wrist")

AGENT = TeachWithSimCameras

__all__ = ["AGENT"]
