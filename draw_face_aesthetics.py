import cv2
import numpy as np
import argparse
import mediapipe as mp
from utils import config 
from utils.rotate import align_by_pupils
from utils.angle_compute import calculate_angle_of_line,calculate_angle_with_vertical_axis,calculate_angle_between_two_lines_vector,calculate_angle_with_x_axis
from typing import Any, Dict, Tuple, Optional
from utils.coordinate_compute import get_Left_Right_center_eye_points, euclidean_distance, get_midpoint_coordinate,get_outer_right_eye_coordinate,to_pixel_coordinate,get_pts,get_landmarks ,get_nose_coordinate
from utils.draws import draw_point, draw_text,draw_infinite_line,draw_perpendicular_through_midpoint,draw_line_between_two_points,draw_line_with_dual_angles
import time


def process_image(img, out_path: Optional[str] = None, show: bool = False) -> np.ndarray:
    """Run aesthetic facial landmark overlay pipeline.

    Args:
        img_path: Path to input image.
        out_path: Optional path to save the rendered overlay image.
        show: Whether to display a preview window.

    Returns:
        The output image with overlays drawn.
    """
    h, w = img.shape[:2]
    lms = get_landmarks(img)
    # --- Collect needed points ---
    pts = get_pts(
        lms, w, h,
        [
            "forehead_top", "chin", "zygion_L", "zygion_R",
            "gonion_L", "gonion_R", "face_L", "face_R",
            "eye_outer_L", "eye_inner_L", "eye_inner_R",
            "mouth_corner_L", "mouth_corner_R", "upper_lip_mid", "lower_lip_mid","eye_outer_L","eye_outer_R"
        ]
    )
    
    pts["eye_center_L"],pts["eye_center_R"] = get_Left_Right_center_eye_points(lms,w,h)
    pts["middle_eye_center"] = get_midpoint_coordinate(pts["eye_center_L"],pts["eye_center_R"])
    pts["middle_nose"] = get_nose_coordinate(lms,w,h)
   
    # --- Core distances/ratios ---
    height_face = euclidean_distance(pts["forehead_top"], pts["chin"])
    width_face  = euclidean_distance(pts["face_L"], pts["face_R"])             # overall width
    bizygo      = euclidean_distance(pts["zygion_L"], pts["zygion_R"])          # bizygomatic width
    bigonial    = euclidean_distance(pts["gonion_L"], pts["gonion_R"])          # bigonial width
    ratio_hw = (height_face / width_face) if width_face > 1e-6 else 0.0
    ratio_bi = (bigonial / bizygo) if bizygo > 1e-6 else 0.0

    # --- Aesthetics overlay drawing ---
    out = img.copy()
    # dynamic thickness & scale
    base = max(h, w)
    th = max(2, base // 900)
    r  = max(3, base // 350)
    ts_big = max(0.8, base / 1600.0)
    ts_sm  = max(0.6, base / 1800.0)
 
    # Horizontal through zygomatic region (use mean y of zygions)
    y_zyg = int((pts["zygion_L"][1] + pts["zygion_R"][1]) / 2)

    # Horizontal through mandibular angles
    y_gon = int((pts["gonion_L"][1] + pts["gonion_R"][1]) / 2)

    # Compute additional anatomical proxies
    glabella_base = get_midpoint_coordinate(pts["eye_inner_L"], pts["eye_inner_R"])  # between inner canthi
    # Slight upward offset to reach glabella position
    glabella = (glabella_base[0], max(0, int(glabella_base[1] - 0.03 * h)))

    stomion = get_midpoint_coordinate(pts["upper_lip_mid"], pts["lower_lip_mid"])  # midpoint between lips

    labeled_points = {
        # "Tr": pts["forehead_top"],        # Trichion
        # "G'": glabella,                   # Glabella (approx)
        # "Za_L": pts["zygion_L"],         # zygion L
        # "Za_R": pts["zygion_R"],         # zygion R
        "M_L": pts["mouth_corner_L"],    # mouth corner L
        "M_R": pts["mouth_corner_R"],    # mouth corner R
        # "Ag_L": pts["gonion_L"],         # gonion L
        # "Ag_R": pts["gonion_R"],         # gonion R
        "Me'": pts["chin"],   
        "middle_nose": pts["middle_nose"],
        "eye_outer_L": pts["eye_outer_L"],
        "eye_outer_R": pts["eye_outer_R"]
    }
    
    chinDiff = calculate_angle_with_vertical_axis(pts["middle_nose"],pts["chin"])
    print("---" * 100,"chin diff",chinDiff)

    out = draw_line_with_dual_angles(out, pts["mouth_corner_L"], pts["mouth_corner_R"],  th)
    
    out = draw_perpendicular_through_midpoint(out, pts["eye_center_L"], pts["eye_center_R"], (65, 166, 228), th)
    draw_line_between_two_points(out, pts["middle_nose"], pts["chin"],  (41, 103, 32) , th)
    
    # Vẽ đường mắt với mũi tên chỉ hướng
    out = draw_line_with_dual_angles(out, pts["eye_outer_L"], pts["eye_outer_R"],  th)
    
    for label, p in labeled_points.items():
        draw_point(out, p, color=(0, 0, 255), r=r, thick=-1)
        if label.startswith("Ca_"):
            disp = "Ca"
        elif label.startswith("Za_"):
            disp = "Za"
        elif label.startswith("Ag_"):
            disp = "Ag"
        else:
            disp = ""
        dx = 6
        dy = -6 if disp in ["Tr", "G'", "Ca"] else 12
        draw_text(out, disp, (p[0] + dx, p[1] + dy), ts_sm, color=(255, 255, 255), thick=1)

    
    # --- Optional metrics (kept small, bottom-left) ---
    draw_text(out, f"H/W: {ratio_hw:.2f}", (20, 30), ts_sm, color=(200,200,200), thick=1)
    draw_text(out, f"Go/Za: {ratio_bi:.2f}", (20, 55), ts_sm, color=(200,200,200), thick=1)

    # Save / Show
    if out_path:
        cv2.imwrite(out_path, out)
    if show:
        cv2.imshow("Aesthetic Overlay", out)
        cv2.waitKey(0)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--img", default=config.INPUT_PATH, help="Path to input image")
    parser.add_argument("--out",default=f"{config.OUTPUT_PATH}/{config.FILE_NAME}_aesthetics_points.png", help="Path to save output image")
    parser.add_argument("--show", action="store_true", help="Show window preview")
    args = parser.parse_args()
    img = cv2.imread(args.img)
    img_rotated, err = align_by_pupils(img)
    img_rotatedd, err = align_by_pupils(img_rotated)
    
    if err:
        print(err)
    else:
        process_image(img_rotatedd, args.out, args.show)
         