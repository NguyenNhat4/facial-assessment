import cv2
import mediapipe as mp
from numpy import True_
from utils import config
from utils.coordinate_compute import get_Left_Right_center_eye_points,get_landmarks,to_pixel_coordinate
from utils.angle_compute import calculate_angle_of_line
from utils.draws import draw_point  
from utils.rotate import align_by_pupils

img = cv2.imread(config.INPUT_PATH)
img_rotated, err = align_by_pupils(img)
h, w = img_rotated.shape[:2]
for lm in get_landmarks(img_rotated):
    x, y = to_pixel_coordinate(lm,w,h)
    cv2.circle(img_rotated, (x, y), 3, (0, 0, 255), -1) 

cv2.imwrite(f"{config.OUTPUT_PATH}/{config.FILE_NAME}_all_points.png", img_rotated)


print("Đã lưu ảnh chấm tất cả các landmark vào all_landmarks.png")
