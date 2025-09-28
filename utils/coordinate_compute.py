import mediapipe as mp
import cv2
from typing import Tuple,Dict,Any
import numpy as np
LM = {
    "forehead_top": 10,     # top/forehead region
    "chin": 152,            # menton / chin
    "zygion_L": 234,         # left zygomatic (cheekbone)
    "zygion_R": 447,        # right zygomatic
    "gonion_L": 172,         # left mandibular angle
    "gonion_R": 397,        # right mandibular angle
    "face_L": 234,          # left-most cheek contour
    "face_R": 454,          # right-most cheek contour
    "eye_inner_L": 133,     # inner canthus left (for glabella estimate)
    "eye_inner_R": 362,     # inner canthus right (for glabella estimate)
    "mouth_corner_L": 61,   # left mouth corner
    "mouth_corner_R": 291,  # right mouth corner
    "upper_lip_mid": 13,    # upper lip midpoint
    "lower_lip_mid": 14,    # lower lip midpoint
    "eye_outer_L": 130,     # outer canthus left
    "eye_outer_R": 359,     # outer canthus right
}
# --------- Landmark indices (approximate anthropometric proxies) ----------
def process_image_for_landmarks(img):
    mp_face = mp.solutions.face_mesh
    with mp_face.FaceMesh(static_image_mode=True, refine_landmarks=True,
                          max_num_faces=1, min_detection_confidence=0.7) as fm:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        res = fm.process(rgb)
    return res
def get_landmarks(img):
    res = process_image_for_landmarks(img)
    if not res.multi_face_landmarks:
        raise RuntimeError("No face detected.")
    return res.multi_face_landmarks[0].landmark

# ---------- 1) Tìm tâm mắt (ưu tiên iris; fallback cụm mốc quanh mắt) ----------
# toạ độ 2 đồng tử 

def get_pts(landmarks: Any, w: int, h: int, names: Tuple[str, ...] | list[str]) -> Dict[str, Tuple[int, int]]:
    """Gather named landmark pixels from a landmark list."""
    return {n: to_pixel_coordinate(landmarks[LM[n]], w, h) for n in names}

def get_point(landmark,w,h,name):
    return  to_pixel_coordinate(landmark[LM[name]], w, h) 

def get_Left_Right_center_eye_points(landmark,w,h):
    def avg(ids):
        xs = [landmark[i].x for i in ids]; ys = [landmark[i].y for i in ids]
        return (int(sum(xs)/len(xs)), int(sum(ys)/len(ys)))
    # Ưu tiên iris 468/473
    try:
        L = (int(landmark[468].x * w), int(landmark[468].y * h))  # ADD int()
        R = (int(landmark[473].x * w), int(landmark[473].y * h))  # ADD int()
    except Exception:
        # Fallback: cụm quanh mắt
        avg_L = avg([33,133,159,145])
        avg_R = avg([263,362,386,374])
        L = (int(avg_L[0] * w), int(avg_L[1] * h))  # ADD int()
        R = (int(avg_R[0] * w), int(avg_R[1] * h))  # ADD int()
    return L, R

def to_pixel_coordinate(landmark: any, w: int, h: int) -> Tuple[int, int]:
    """Convert a normalized landmark to integer pixel coordinates."""
    return (int(landmark.x * w), int(landmark.y * h))


def euclidean_distance(p1: Tuple[int, int], p2: Tuple[int, int]) -> float:
    """Compute Euclidean distance between two pixel coordinates."""
    return float(np.hypot(p1[0] - p2[0], p1[1] - p2[1]))

def get_midpoint_coordinate(p1: Tuple[int, int], p2: Tuple[int, int]) -> Tuple[int, int]:
    """Return midpoint between two pixel coordinates."""
    return (int((p1[0] + p2[0]) / 2), int((p1[1] + p2[1]) / 2))

def get_outer_right_eye_coordinate(landmark, w, h):
    """
    coor_359, coor_255: tuple (x, y)
    return: tuple (x, y_new)
    """
    x, _ = to_pixel_coordinate(landmark[359], w, h)
    __, y = to_pixel_coordinate(landmark[446], w, h)
    return (x, y)

def get_nose_coordinate(landmark, w, h):
    L, R = get_Left_Right_center_eye_points(landmark,w,h)
    x = get_midpoint_coordinate(L,R)[0]
    y = int(landmark[19].y * h)
    return (x, y)

