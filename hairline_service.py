#!/usr/bin/python
# -*- encoding: utf-8 -*-

import io
import json
import os
import os.path as osp
from typing import Tuple, Optional
from utils import config
import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torchvision.transforms as T
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import StreamingResponse
import mediapipe as mp
from utils import config

from facialParsing.model import BiSeNet
# =========================
#  Helpers: mask & hairline
# =========================

def postprocess_hair_mask(parsing_orig: np.ndarray) -> np.ndarray:
    """
    parsing_orig: (H,W) uint8, nhãn CelebAMask-HQ (0..18)
    Hair = 13, loại bỏ 'hat'=14.
    Trả về mask tóc (H,W) uint8 {0,255}
    """
    hair = (parsing_orig == 13).astype(np.uint8) * 255
    # làm mượt biên cho ổn định
    kernel = np.ones((5,5), np.uint8)
    hair = cv2.morphologyEx(hair, cv2.MORPH_CLOSE, kernel, iterations=1)
    hair = cv2.GaussianBlur(hair, (5,5), 0)
    return hair

def find_tr_along_midline(hair_mask: np.ndarray,
                          glabella_xy: tuple, chin_xy: tuple) -> tuple | None:
    """
    Quét từ glabella lên trên dọc midline (glabella<-chin) trên hair_mask.
    Hairline = chuyển 0->1 đầu tiên bền vững.
    """
    h, w = hair_mask.shape
    gx, gy = map(float, glabella_xy)
    cx, cy = map(float, chin_xy)

    v = np.array([gx - cx, gy - cy], dtype=np.float32)
    n = np.linalg.norm(v) + 1e-6
    v /= n
    start = np.array([gx, gy], dtype=np.float32)
    end   = start - v * (0.35 * h)  # quét lên ~35% chiều cao ảnh

    N = 500
    ts = np.linspace(0, 1, N)
    pts = (start[None,:] + (end-start)[None,:]*ts[:,None]).astype(np.int32)
    pts[:,0] = np.clip(pts[:,0], 0, w-1)
    pts[:,1] = np.clip(pts[:,1], 0, h-1)

    vals = hair_mask[pts[:,1], pts[:,0]] > 127
    k = 4  # yêu cầu >=4 mẫu liên tiếp trong vùng tóc
    for i in range(len(vals)-k):
        if (not vals[i]) and np.all(vals[i+1:i+1+k]):
            p, q = pts[i], pts[i+1]
            return (int((p[0]+q[0])//2), int((p[1]+q[1])//2))
    return None

def draw_debug_overlay(img_bgr: np.ndarray,
                       hair_mask: np.ndarray,
                       tr: tuple, glabella: tuple, chin: tuple) -> np.ndarray:
    vis = img_bgr.copy()
    # biên tóc
    cnts, _ = cv2.findContours((hair_mask>127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, cnts, -1, (0,255,0), 1)
    # midline
    cv2.line(vis, (int(chin[0]), int(chin[1])), (int(glabella[0]), int(glabella[1])), (0,255,255), 1)
    # điểm
    cv2.circle(vis, (int(glabella[0]), int(glabella[1])), 3, (0,255,255), -1)
    cv2.circle(vis, (int(chin[0]), int(chin[1])), 3, (255,0,0), -1)
    cv2.circle(vis, (int(tr[0]), int(tr[1])), 4, (0,0,255), -1)
    cv2.putText(vis, "Tr", (int(tr[0])+5, int(tr[1])-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 1, cv2.LINE_AA)
    return vis

# Minimal image with only Tr visualized
def draw_tr_only(img_bgr: np.ndarray, tr: tuple) -> np.ndarray:
    vis = img_bgr.copy()
    cv2.circle(vis, (int(tr[0]), int(tr[1])), 5, (0, 0, 255), -1)
    cv2.putText(vis, "Tr", (int(tr[0]) + 6, int(tr[1]) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
    return vis

# (SƯgiữ lại nếu bạn còn muốn xem bản đồ parsing màu)
def vis_parsing_maps(im, parsing_anno, stride, save_im=False, save_path='vis_results/parsing_map_on_im.jpg'):
    part_colors = [[255, 0, 0], [255, 85, 0], [255, 170, 0],
                   [255, 0, 85], [255, 0, 170],
                   [0, 255, 0], [85, 255, 0], [170, 255, 0],
                   [0, 255, 85], [0, 255, 170],
                   [0, 0, 255], [85, 0, 255], [170, 0, 255],
                   [0, 85, 255], [0, 170, 255],
                   [255, 255, 0], [255, 255, 85], [255, 255, 170],
                   [255, 0, 255], [255, 85, 255], [255, 170, 255],
                   [0, 255, 255], [85, 255, 255], [170, 255, 255]]
    im = np.array(im)
    vis_im = im.copy().astype(np.uint8)
    vis_parsing_anno = parsing_anno.copy().astype(np.uint8)
    vis_parsing_anno = cv2.resize(vis_parsing_anno, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)
    vis_parsing_anno_color = np.zeros((vis_parsing_anno.shape[0], vis_parsing_anno.shape[1], 3)) + 255
    num_of_class = np.max(vis_parsing_anno)
    for pi in range(1, num_of_class + 1):
        index = np.where(vis_parsing_anno == pi)
        vis_parsing_anno_color[index[0], index[1], :] = part_colors[pi]
    vis_parsing_anno_color = vis_parsing_anno_color.astype(np.uint8)
    vis_im = cv2.addWeighted(cv2.cvtColor(vis_im, cv2.COLOR_RGB2BGR), 0.4, vis_parsing_anno_color, 0.6, 0)
    if save_im:
        cv2.imwrite(save_path[:-4] +'.png', vis_parsing_anno)
        cv2.imwrite(save_path, vis_im, [int(cv2.IMWRITE_JPEG_QUALITY), 100])

# =========================
#  Inference + Hairline (API)
# =========================

# Reuse existing helpers: postprocess_hair_mask, draw_debug_overlay, find_tr_along_midline

def _resolve_weights_path(cp: str) -> str:
    if osp.isabs(cp) and osp.exists(cp):
        return cp
    candidates = [
        osp.join('res/cp', cp),
        osp.join(config.MODEL_FOLDER_PATH, cp),
        config.MODEL_PATH if osp.basename(config.MODEL_PATH) == cp else None
    ]
    for p in candidates:
        if p and osp.exists(p):
            return p
    raise FileNotFoundError(
        f"Cannot find weights for '{cp}'. Checked: res/cp, {config.MODEL_FOLDER_PATH}, {config.MODEL_PATH}"
    )

def _load_bisenet(device: str) -> nn.Module:
    net = BiSeNet(n_classes=19).to(device)
    weights_path = _resolve_weights_path(config.MODEL_NAME)
    try:
        state = torch.load(weights_path, map_location=device, weights_only=True)
    except TypeError:
        state = torch.load(weights_path, map_location=device)
    net.load_state_dict(state)
    net.eval()
    return net

def _run_segmentation(net: nn.Module, device: str, pil_img: Image.Image) -> np.ndarray:
    w0, h0 = pil_img.size
    inp = T.Compose([
        T.Resize((512, 512), interpolation=T.InterpolationMode.BILINEAR),
        T.ToTensor(),
        T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])(pil_img).unsqueeze(0).to(device)
    with torch.no_grad():
        out = net(inp)[0]
        parsing = out.squeeze(0).argmax(0).cpu().numpy().astype(np.uint8)
    parsing = cv2.resize(parsing, (w0, h0), interpolation=cv2.INTER_NEAREST)
    return parsing

# Estimate glabella (from inner canthi, slight upward offset) and chin (LM 152)
def _estimate_glabella_and_chin(pil_img: Image.Image) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    h, w = img_bgr.shape[:2]

    def to_pixel(lm):
        return (int(lm.x * w), int(lm.y * h))

    mp_face = mp.solutions.face_mesh
    with mp_face.FaceMesh(
        static_image_mode=True,
        refine_landmarks=False,
        max_num_faces=1,
        min_detection_confidence=0.7,
    ) as fm:
        res = fm.process(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))

    if not res.multi_face_landmarks:
        mid_x = w // 2
        return (mid_x, int(0.4 * h)), (mid_x, int(0.9 * h))

    lms = res.multi_face_landmarks[0].landmark
    inner_L = to_pixel(lms[133])
    inner_R = to_pixel(lms[362])
    chin_pt = to_pixel(lms[152])

    glabella_base = (int((inner_L[0] + inner_R[0]) / 2), int((inner_L[1] + inner_R[1]) / 2))
    glabella_pt = (glabella_base[0], max(0, int(glabella_base[1] - 0.03 * h)))
    return glabella_pt, chin_pt

def _ensure_output_dir() -> str:
    out_dir = osp.join('assets', 'outputs')
    os.makedirs(out_dir, exist_ok=True)
    return out_dir

def _save_overlay_and_json(
    base_name: str,
    pil_img: Image.Image,
    hair_mask: np.ndarray,
    tr_xy: Tuple[int, int],
    glabella_xy: Tuple[int, int],
    chin_xy: Tuple[int, int]
) -> Tuple[str, str]:
    out_dir = _ensure_output_dir()
    # Save overlay PNG named exactly by image base name
    bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    overlay = draw_debug_overlay(bgr, hair_mask, tr_xy, glabella_xy, chin_xy)
    overlay_path = osp.join(out_dir, f"{base_name}.png")
    cv2.imwrite(overlay_path, overlay)

    # Update public JSON (append/merge under key = image name)
    results_path = osp.join(out_dir, 'results.json')
    db = {}
    if osp.exists(results_path):
        try:
            with open(results_path, 'r', encoding='utf-8') as f:
                db = json.load(f)
        except Exception:
            db = {}
    db.setdefault(base_name, {})
    db[base_name].update({
        "Tr": {"x": int(tr_xy[0]), "y": int(tr_xy[1])},
        "glabella": {"x": int(glabella_xy[0]), "y": int(glabella_xy[1])},
        "chin": {"x": int(chin_xy[0]), "y": int(chin_xy[1])}
    })
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(db, f, ensure_ascii=False, indent=2)
    return overlay_path, results_path


app = FastAPI()
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
MODEL = _load_bisenet(DEVICE)


@app.post('/hairline')
async def hairline_api(
    file: UploadFile = File(...)
):
    # Read image
    image_bytes = await file.read()
    pil_img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    base = osp.splitext(osp.basename(file.filename or 'image'))[0]

    # Segmentation → hair mask
    parsing = _run_segmentation(MODEL, DEVICE, pil_img)
    hair_mask = postprocess_hair_mask(parsing)

    # Determine reference points automatically
    glabella, chin = _estimate_glabella_and_chin(pil_img)

    # Hairline Tr
    tr = find_tr_along_midline(hair_mask, glabella, chin)
    if tr is None:
        dy = chin[1] - glabella[1]
        tr = (glabella[0], int(glabella[1] - 0.30 * dy))

    # Build minimal overlay image and return PNG
    bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    vis = draw_tr_only(bgr, tr)
    success, png = cv2.imencode('.png', vis)
    assert success, 'Failed to encode PNG'
    return StreamingResponse(
        io.BytesIO(png.tobytes()),
        media_type='image/png',
        headers={"Content-Disposition": f"inline; filename={base}_tr.png"}
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("hairline_service:app", host="0.0.0.0", port=8005)