import numpy as np

from nexusstep.simulation import Body, walking_pose
from nexusstep.skeleton import INDEX


def test_bone_lengths_constant_and_feet_above_floor():
    body = Body()
    for t in np.linspace(0, 3, 40):
        p = walking_pose(body, t)
        for s in ("l", "r"):
            thigh = np.linalg.norm(p[INDEX[f"{s}_hip"]] - p[INDEX[f"{s}_knee"]])
            shank = np.linalg.norm(p[INDEX[f"{s}_knee"]] - p[INDEX[f"{s}_ankle"]])
            assert abs(thigh - body.thigh) < 1e-9 and abs(shank - body.shank) < 1e-9
        assert min(p[INDEX["l_ankle"], 2], p[INDEX["r_ankle"], 2]) > 0.079
