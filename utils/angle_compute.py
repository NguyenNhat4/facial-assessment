import math
import numpy as np
from typing import Tuple
    
def calculate_angle_of_line(point1, point2):
    # eye_outer_L and eye_outer_R are tuples of (x, y) coordinates
    x1, y1 = point1
    x2, y2 = point2
    
    # Calculate the differences
    dx = x2 - x1
    dy = y2 - y1
    
    # Calculate the angle in radians
    angle_rad = math.atan2(dy, dx)
    
    # Convert the angle to degrees
    angle_deg = math.degrees(angle_rad)
    
    return angle_deg


def calculate_angle_between_two_lines_vector(line1_point1, line1_point2, line2_point1, line2_point2):
    """
    Tính góc giữa 2 đường thẳng sử dụng phương pháp vector.
    
    Args:
        line1_point1: Điểm đầu của đường thẳng 1 (x1, y1)
        line1_point2: Điểm cuối của đường thẳng 1 (x2, y2) 
        line2_point1: Điểm đầu của đường thẳng 2 (x3, y3)
        line2_point2: Điểm cuối của đường thẳng 2 (x4, y4)
    
    Returns:
        float: Góc giữa 2 đường thẳng (độ), luôn trong khoảng [0, 90]
    """
    # Tạo vector phương của từng đường thẳng
    vector1 = np.array([line1_point2[0] - line1_point1[0], line1_point2[1] - line1_point1[1]])
    vector2 = np.array([line2_point2[0] - line2_point1[0], line2_point2[1] - line2_point1[1]])
    
    # Tính tích vô hướng (dot product)
    dot_product = np.dot(vector1, vector2)
    
    # Tính độ dài của từng vector
    norm1 = np.linalg.norm(vector1)
    norm2 = np.linalg.norm(vector2)
    
    # Tránh chia cho 0
    if norm1 == 0 or norm2 == 0:
        return 0.0
    
    # Tính cosine của góc
    cos_angle = dot_product / (norm1 * norm2)
    
    # Đảm bảo cos_angle trong khoảng [-1, 1] để tránh lỗi numerical
    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    
    # Tính góc (radian)
    angle_rad = math.acos(abs(cos_angle))  # abs() để luôn có góc nhọn
    
    # Chuyển về độ
    angle_deg = math.degrees(angle_rad)
    
    return angle_deg


def calculate_angle_between_two_lines_slope(line1_point1, line1_point2, line2_point1, line2_point2):
    """
    Tính góc giữa 2 đường thẳng sử dụng phương pháp độ dốc (slope).
    
    Args:
        line1_point1: Điểm đầu của đường thẳng 1 (x1, y1)
        line1_point2: Điểm cuối của đường thẳng 1 (x2, y2)
        line2_point1: Điểm đầu của đường thẳng 2 (x3, y3) 
        line2_point2: Điểm cuối của đường thẳng 2 (x4, y4)
    
    Returns:
        float: Góc giữa 2 đường thẳng (độ), luôn trong khoảng [0, 90]
    """
    # Tính độ dốc của từng đường thẳng
    dx1 = line1_point2[0] - line1_point1[0]
    dy1 = line1_point2[1] - line1_point1[1]
    
    dx2 = line2_point2[0] - line2_point1[0]
    dy2 = line2_point2[1] - line2_point1[1]
    
    # Xử lý trường hợp đường thẳng đứng
    if dx1 == 0 and dx2 == 0:  # Cả 2 đều thẳng đứng
        return 0.0
    elif dx1 == 0:  # Đường thẳng 1 thẳng đứng
        slope2 = dy2 / dx2
        angle_rad = math.atan(abs(slope2))
        return 90.0 - math.degrees(angle_rad)
    elif dx2 == 0:  # Đường thẳng 2 thẳng đứng  
        slope1 = dy1 / dx1
        angle_rad = math.atan(abs(slope1))
        return 90.0 - math.degrees(angle_rad)
    
    # Tính độ dốc
    slope1 = dy1 / dx1
    slope2 = dy2 / dx2
    
    # Công thức tính góc giữa 2 đường thẳng: tan(θ) = |(m1 - m2) / (1 + m1*m2)|
    numerator = abs(slope1 - slope2)
    denominator = 1 + slope1 * slope2
    
    # Xử lý trường hợp 2 đường thẳng vuông góc (denominator = 0)
    if abs(denominator) < 1e-10:
        return 90.0
    
    tan_angle = numerator / abs(denominator)
    angle_rad = math.atan(tan_angle)
    angle_deg = math.degrees(angle_rad)
    
    return angle_deg


def calculate_angle_between_two_lines(line1_point1, line1_point2, line2_point1, line2_point2, method='vector'):
    """
    Hàm tổng quát để tính góc giữa 2 đường thẳng.
    
    Args:
        line1_point1: Điểm đầu của đường thẳng 1 (x1, y1)
        line1_point2: Điểm cuối của đường thẳng 1 (x2, y2)
        line2_point1: Điểm đầu của đường thẳng 2 (x3, y3)
        line2_point2: Điểm cuối của đường thẳng 2 (x4, y4)
        method: 'vector' hoặc 'slope' - phương pháp tính toán
    
    Returns:
        float: Góc giữa 2 đường thẳng (độ), luôn trong khoảng [0, 90]
    """
    if method == 'vector':
        return calculate_angle_between_two_lines_vector(line1_point1, line1_point2, line2_point1, line2_point2)
    elif method == 'slope':
        return calculate_angle_between_two_lines_slope(line1_point1, line1_point2, line2_point1, line2_point2)
    else:
        raise ValueError("Method phải là 'vector' hoặc 'slope'")


def calculate_angle_with_vertical_axis(point1: Tuple[int, int], point2: Tuple[int, int]):
    """
    Tính góc giữa đường thẳng tạo bởi 2 điểm với trục Y (thẳng đứng).
    
    Args:
        point1 (tuple): Điểm đầu (x1, y1)
        point2 (tuple): Điểm cuối (x2, y2)
    
    Returns:
        float: Góc với trục Y (độ), trong khoảng [0, 90]
               - 0° = thẳng đứng
               - 90° = nằm ngang
    """
    x1, y1 = point1
    x2, y2 = point2

    dx = x2 - x1
    dy = y2 - y1

    # Độ dài vector
    length = math.hypot(dx, dy)
    if length == 0:
        raise ValueError("Hai điểm trùng nhau, không xác định được góc")

    # cos(theta) = dy / sqrt(dx^2 + dy^2)
    cos_theta = dy / length

    # Lấy trị tuyệt đối để luôn trong [0, 90]
    angle_rad = math.acos(abs(cos_theta))
    angle_deg = math.degrees(angle_rad)

    return angle_deg

def calculate_angle_with_x_axis(p1, p2):
    """
    < 0 nếu p2 có y thấp hơn, > 0 nếu p2 có y cao hơn
    """
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]

    angle_rad = math.atan2(dy, dx)   # so với trục X
    angle_deg = math.degrees(angle_rad)

    return angle_deg