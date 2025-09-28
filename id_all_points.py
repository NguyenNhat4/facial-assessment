import cv2
import mediapipe as mp
from utils import config
from  utils.rotate import align_by_pupils
from utils.coordinate_compute import to_pixel_coordinate,get_landmarks
# Đọc ảnh
img = cv2.imread(config.INPUT_PATH)
rotated_img, err = align_by_pupils(img)
h, w = rotated_img.shape[:2]

for idx, lm in enumerate(get_landmarks(rotated_img)):
    x, y = to_pixel_coordinate(lm,w,h)
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.25   # nhỏ hơn nữa
    thick = 1
    # Cách 1: chữ có viền để nổi bật (không cần nền)
    cv2.putText(rotated_img, str(idx), (x, y),
                font, scale, (0, 0, 0), 2, cv2.LINE_AA)      # viền đen
    cv2.putText(rotated_img, str(idx), (x, y),
                font, scale, (255, 255, 255), thick, cv2.LINE_AA)  # chữ trắng
    
# Lưu kết quả
cv2.imwrite(f"{config.OUTPUT_PATH}/{config.FILE_NAME}_id_all_points.png", rotated_img)
print("Đã lưu ảnh chấm tất cả các landmark vào all_landmarks.png")
