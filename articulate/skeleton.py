"""Humanoid skeleton definition (Halpe-26 keypoints -> articulation joints)."""
from __future__ import annotations

# Halpe-26 keypoint indices (RTMPose body7-halpe26)
HALPE = [
    "nose", "l_eye", "r_eye", "l_ear", "r_ear",
    "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist",
    "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle",
    "head", "neck", "hip",
    "l_big_toe", "r_big_toe", "l_small_toe", "r_small_toe", "l_heel", "r_heel",
]
KP = {n: i for i, n in enumerate(HALPE)}


def flip_index():
    """Permutation that swaps left/right keypoints."""
    perm = list(range(len(HALPE)))
    for i, n in enumerate(HALPE):
        if n.startswith("l_"):
            perm[i] = KP["r_" + n[2:]]
        elif n.startswith("r_"):
            perm[i] = KP["l_" + n[2:]]
    return perm


FLIP = flip_index()
SYMMETRIC = [i for i, n in enumerate(HALPE) if n[:2] in ("l_", "r_")]

# Body segments (rigid parts after articulation). Each has a parent joint
# (None for the root) and the "bone" polyline of 3D landmarks it contains,
# used as watershed markers.
#   joint name -> (parent segment, child segment, kind)
# kind: 'ball' (3-DOF), 'hinge' (1-DOF), 'swivel' (twist + small tilt)
SEGMENTS = {
    "pelvis":       {"bone": ["hip", "l_hip", "r_hip"]},
    "chest":        {"bone": ["waist", "chest"]},
    "head":         {"bone": ["neck", "head"]},
    "l_upper_arm":  {"bone": ["l_shoulder", "l_elbow"]},
    "l_forearm":    {"bone": ["l_elbow", "l_wrist"]},
    "l_hand":       {"bone": ["l_wrist", "l_hand"]},
    "r_upper_arm":  {"bone": ["r_shoulder", "r_elbow"]},
    "r_forearm":    {"bone": ["r_elbow", "r_wrist"]},
    "r_hand":       {"bone": ["r_wrist", "r_hand"]},
    "l_thigh":      {"bone": ["l_hip", "l_knee"]},
    "l_shin":       {"bone": ["l_knee", "l_ankle"]},
    "l_foot":       {"bone": ["l_ankle", "l_toe"]},
    "r_thigh":      {"bone": ["r_hip", "r_knee"]},
    "r_shin":       {"bone": ["r_knee", "r_ankle"]},
    "r_foot":       {"bone": ["r_ankle", "r_toe"]},
}

# articulation joints: name -> parent seg, child seg, joint landmark, kind
JOINTS = {
    "waist":      ("pelvis", "chest", "waist", "swivel"),
    "neck":       ("chest", "head", "neck", "ball"),
    "l_shoulder": ("chest", "l_upper_arm", "l_shoulder", "ball"),
    "r_shoulder": ("chest", "r_upper_arm", "r_shoulder", "ball"),
    "l_elbow":    ("l_upper_arm", "l_forearm", "l_elbow", "hinge"),
    "r_elbow":    ("r_upper_arm", "r_forearm", "r_elbow", "hinge"),
    "l_wrist":    ("l_forearm", "l_hand", "l_wrist", "ball"),
    "r_wrist":    ("r_forearm", "r_hand", "r_wrist", "ball"),
    "l_hip":      ("pelvis", "l_thigh", "l_hip", "ball"),
    "r_hip":      ("pelvis", "r_thigh", "r_hip", "ball"),
    "l_knee":     ("l_thigh", "l_shin", "l_knee", "hinge"),
    "r_knee":     ("r_thigh", "r_shin", "r_knee", "hinge"),
    "l_ankle":    ("l_shin", "l_foot", "l_ankle", "ball"),
    "r_ankle":    ("r_shin", "r_foot", "r_ankle", "ball"),
}

DEFAULT_JOINTS = [
    "waist", "neck", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow",
    "l_wrist", "r_wrist", "l_hip", "r_hip", "l_knee", "r_knee",
]

# joint presets (number of articulation points)
PRESETS = {
    "4": ["l_shoulder", "r_shoulder", "l_hip", "r_hip"],
    "5": ["neck", "l_shoulder", "r_shoulder", "l_hip", "r_hip"],
    "6": ["waist", "neck", "l_shoulder", "r_shoulder", "l_hip", "r_hip"],
    "10": ["waist", "neck", "l_shoulder", "r_shoulder", "l_hip", "r_hip",
           "l_elbow", "r_elbow", "l_knee", "r_knee"],
    "12": DEFAULT_JOINTS,
    "14": DEFAULT_JOINTS + ["l_ankle", "r_ankle"],
}
PRESET_LABELS = {
    "4": "4 - shoulders + hips",
    "5": "5 - + neck",
    "6": "6 - + torso/waist",
    "10": "10 - + elbows + knees",
    "12": "12 - + wrists",
    "14": "14 - + ankles (full)",
}
