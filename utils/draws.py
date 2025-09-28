import cv2
from typing import Tuple
import numpy as np
import math
from PIL import ImageFont, ImageDraw, Image

def draw_text_unicode(img, text, pos, font_size=20, color=(255,255,255)):
    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)

    # Font Unicode (đảm bảo máy có file font .ttf hỗ trợ ký tự °)
    font = ImageFont.truetype("arial.ttf", font_size)

    draw.text((int(pos[0]), int(pos[1])), text, font=font, fill=color)
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

def draw_point(img: np.ndarray, p: Tuple[int, int], color: Tuple[int, int, int] = (255, 0, 0), r: int = 2, thick: int = -1) -> None:
    """Draw a point on image."""
    cv2.circle(img, p, r, color, thick, lineType=cv2.LINE_AA)

def draw_text(img: np.ndarray, text: str, org: Tuple[int, int], scale: float, color: Tuple[int, int, int] = (0, 0, 255), thick: int = 2) -> None:
    """Draw anti-aliased text on image."""
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def draw_line_between_two_points(img: np.ndarray, pt1: Tuple[int, int], pt2: Tuple[int, int], color: Tuple[int, int, int] = (0, 255, 0), thickness: int = 2) -> None:
    """Draw a line segment between two points."""
    cv2.line(img, pt1, pt2, color, thickness, cv2.LINE_AA)
    
    
def draw_infinite_line(img, pt1, pt2, color, thickness=2):
    h, w = img.shape[:2]
    x1, y1 = pt1
    x2, y2 = pt2

    if x1 == x2:  # đường thẳng đứng
        cv2.line(img, (x1, 0), (x1, h), color, thickness, cv2.LINE_AA)
    else:
        m = (y2 - y1) / (x2 - x1)   # hệ số góc
        b = y1 - m * x1             # hệ số chặn

        # giao với cạnh trái (x=0) và phải (x=w)
        y_left = int(b)
        y_right = int(m * w + b)

        cv2.line(img, (0, y_left), (w, y_right), color, thickness, cv2.LINE_AA)

    return img

def draw_perpendicular_through_midpoint(img, p1, p2, color=(0,0,255), thickness=2):
    """
    Vẽ đường thẳng vuông góc qua trung điểm của p1 và p2.
    """
    h, w = img.shape[:2]

    # Trung điểm
    mx, my = ( (p1[0] + p2[0]) / 2 , (p1[1] + p2[1]) / 2 )

    # Vector nối 2 điểm
    dx, dy = (p2[0] - p1[0], p2[1] - p1[1])

    # Vector vuông góc
    vx, vy = -dy, dx

    # Chuẩn hóa
    norm = np.hypot(vx, vy)
    if norm == 0: 
        return img  # 2 điểm trùng nhau thì bỏ qua
    vx, vy = vx / norm, vy / norm

    # Nhân lớn để đi hết ảnh
    scale = max(h, w) * 2
    x1, y1 = int(mx + vx*scale), int(my + vy*scale)
    x2, y2 = int(mx - vx*scale), int(my - vy*scale)

    # Vẽ đường
    cv2.line(img, (x1,y1), (x2,y2), color, thickness, cv2.LINE_AA)
    return img

def draw_line_with_dual_angles(img, pt1, pt2, color=(200,200,200), thickness=2):
    """
    Vẽ line giữa pt1 và pt2, hiển thị góc so với trục X và hướng mũi tên.
    pt1, pt2 : tuple (x,y), góc lệch cùng chiều đồng hồ > 0 ngược thì < 0
    """
     # Vẽ line chính
    img = draw_infinite_line(img, pt1, pt2, color, thickness)
    
    h,w = img.shape[:2]
    base = max(h, w)
    th = max(2, base // 900)
    r  = max(3, base // 350)
    ts_big = max(0.8, base / 1600.0)
    ts_sm  = max(0.6, base / 2000.0)
 
   
    # Vector line
    dx, dy = pt2[0] - pt1[0], pt2[1] - pt1[1]
    L = math.hypot(dx, dy)
    if L == 0:
        return img

    # Góc so với trục X
    angle_deg = math.degrees(math.atan2(dy, dx))
    
    arrow_start_right = pt2  # Bắt đầu từ điểm cuối
    arrow_start_left = pt1  # Bắt đầu từ điểm cuối
    
    # Xác định hướng mũi tên dựa trên góc
    if angle_deg < 0:
        arrow_color = (200,200,200)  # Màu đỏ
        arrow_end_right = (arrow_start_right[0], arrow_start_right[1] - 50)  # Mũi tên chỉ xuống
        arrow_end_left = (arrow_start_left[0], arrow_start_left[1] + 50)  # Mũi tên chỉ lên
    elif angle_deg > 0:
        arrow_color = (200,200,200)  # Màu đỏ
        arrow_start_right = pt2  
        arrow_end_right = (arrow_start_right[0], arrow_start_right[1] +  50)  # Mũi tên chỉ lee 
        arrow_end_left = (arrow_start_left[0], arrow_start_left[1] - 50) 

    if arrow_end_right  is not None:
        cv2.arrowedLine(img, arrow_start_right, arrow_end_right, arrow_color, 3, tipLength=0.3)
        cv2.arrowedLine(img, arrow_start_left, arrow_end_left, arrow_color, 3, tipLength=0.3)
        
    # Hiển thị góc và hướng
    half_distance = (pt2[0] - pt1[0]) / 2
    angle_text = f"{angle_deg:.1f}deg"
    draw_text(img, angle_text, (pt1[0] - int(half_distance), pt1[1] - 5),ts_sm, color=(0, 0, 255), thick=3)
    draw_text(img, angle_text, (pt2[0] + int(0.5*half_distance) , pt2[1] - 5),ts_sm, color=(0, 0, 255), thick=3)

    return img
