import cv2
import mediapipe as mp
from utils import config
from utils.draws import align_by_pupils
# ===== CẤU HÌNH =====
image_path = config.INPUT_PATH
output_path = f"{config.OUTPUT_PATH}/{config.FILE_NAME}_id_shown_point.png"
id_a, id_b = 468, 473          # 2 điểm gốc
t = 0.5                         # 0.5 = trung điểm; 0.3 nghĩa là điểm lệch về id_a 30%
font_scale = 0.45
thickness = 1
# =====================

mp_face = mp.solutions.face_mesh
with mp_face.FaceMesh(static_image_mode=True, refine_landmarks=False,
                      max_num_faces=1, min_detection_confidence=0.5) as fm:
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    res = fm.process(rgb)

if not res.multi_face_landmarks:
    raise RuntimeError("Không tìm thấy khuôn mặt.")

img = cv2.imread(image_path)
h, w = img.shape[:2]
lms = res.multi_face_landmarks[0].landmark

img_rotated, err = align_by_pupils(img,lms)
def to_px(lm):
    return int(lm.x * w), int(lm.y * h)

# --- Lấy 2 landmark gốc
if max(id_a, id_b) >= len(lms):
    raise IndexError("ID vượt quá số landmark có sẵn.")
xa, ya = to_px(lms[id_a])
xb, yb = to_px(lms[id_b])

# --- Tính điểm bổ sung nằm giữa 2 điểm (weighted midpoint)
xm = int((1 - t) * xa + t * xb)
ym = int((1 - t) * ya + t * yb)

# --- Vẽ 2 điểm gốc (tuỳ chọn)
cv2.circle(img, (xa, ya), 3, (0, 0, 255), -1)
cv2.putText(img, str(id_a), (xa+4, ya-4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,0,0), 2, cv2.LINE_AA)
cv2.putText(img, str(id_a), (xa+4, ya-4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,255,255), 1, cv2.LINE_AA)

cv2.circle(img, (xb, yb), 3, (0, 0, 255), -1)
cv2.putText(img, str(id_b), (xb+4, yb-4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,0,0), 2, cv2.LINE_AA)
cv2.putText(img, str(id_b), (xb+4, yb-4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,255,255), 1, cv2.LINE_AA)

# --- Vẽ điểm bổ sung + nhãn
cv2.circle(img, (xm, ym), 3, (0, 0, 255), -1)  # chấm đỏ to để nổi bật
label = f"mid({id_a},{id_b})@t={t:.2f}"
cv2.putText(img, label, (xm+6, ym-6),
            cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0,0,0), 2, cv2.LINE_AA)   # viền đen
cv2.putText(img, label, (xm+6, ym-6),
            cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255,255,255), thickness, cv2.LINE_AA)

cv2.imwrite(output_path, img)
print("Saved:", output_path)
