import cv2, math, numpy as np
from utils.coordinate_compute import get_Left_Right_center_eye_points,get_landmarks
import time
# ---------- 2) Xoay ảnh để đường mắt nằm ngang ----------
def rotate_keep_bounds(img, angle_deg, center):
    """Xoay quanh 'center', mở rộng canvas để không bị cắt mép."""
    (h, w) = img.shape[:2]
    M = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    cos = abs(M[0,0]); sin = abs(M[0,1])
    new_w = int(h*sin + w*cos)
    new_h = int(h*cos + w*sin)
    # điều chỉnh tịnh tiến để center -> giữa canvas mới
    M[0,2] += new_w/2 - center[0]
    M[1,2] += new_h/2 - center[1]
    rotated = cv2.warpAffine(img, M, (new_w, new_h), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
    return rotated


def align_by_pupils(img_bgr):
    """Xoay ảnh để đường qua 2 đồng tử mắt nằm song song với viền. """
    landmarks = get_landmarks(img_bgr)
    w, h = img_bgr.shape[:2]
    pts = get_Left_Right_center_eye_points(landmarks,w,h)
    if pts is None:         
        return None, "Không tìm được mắt. Thử sáng hơn/đối diện camera."
    (x1, y1), (x2, y2) = pts
    dY =  y2 - y1   
    dX = x2 - x1 
    # góc của đường nối 2 mắt
    angle = math.degrees(math.atan2(dY, dX))
    # xoay ngược lại để làm ngang
    center = ((x1 + x2)/2.0, (y1 + y2)/2.0)
    out = rotate_keep_bounds(img_bgr,angle, center)
    return out, None

# # ---------- 3) (Tùy chọn) Chọn tay 2 điểm rồi xoay ----------
# def manual_align(img_bgr):
#     clone = img_bgr.copy()
#     pts = []
#     def click(event, x, y, flags, param):
#         if event == cv2.EVENT_LBUTTONDOWN:
#             pts.append((x,y))
#             cv2.circle(clone, (x,y), 4, (0,255,0), -1)
#             cv2.imshow("Pick 2 pupils", clone)
#     cv2.imshow("Pick 2 pupils", clone)
#     cv2.setMouseCallback("Pick 2 pupils", click)
#     print("Click lần lượt vào đồng tử trái & phải. Nhấn 'q' để huỷ.")
#     while True:
#         k = cv2.waitKey(10) & 0xFF
#         if len(pts) >= 2 or k == ord('q'):
#             break
#     cv2.destroyAllWindows()
#     if len(pts) < 2:
#         return None, "Chưa chọn đủ 2 điểm."
#     (x1,y1),(x2,y2)=pts[:2]
#     angle = math.degrees(math.atan2(y2-y1, x2-x1))
#     center = ((x1+x2)/2.0, (y1+y2)/2.0)
#     out = rotate_keep_bounds(img_bgr, -angle, center)
#     return out, None

# # ---------- 4) Demo ----------
# if __name__ == "__main__":
#     import config
#     path = config.INPUT_PATH
#     img = cv2.imread(path)
#     out, err = align_by_pupils(img)
#     if err:
#         print(err, "=> dùng chế độ chọn tay")
#         out, err = manual_align(img)
#     if out is not None:
#         cv2.imwrite("image_aligned.png", out)
#         print("✅ Đã lưu: image_aligned.png")
#     else:
#         print("❌", err)
