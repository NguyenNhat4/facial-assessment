import cv2
import numpy as np
import mediapipe as mp
from typing import Dict, Tuple, Optional, List
from dataclasses import dataclass
import math
import os
import sys
import argparse

@dataclass
class QualityResult:
    """Kết quả đánh giá chất lượng ảnh"""
    is_valid: bool
    issues: List[str]
    face_angle: Dict[str, float]  # yaw, pitch, roll
    face_size_ratio: float        # IPD/W trên ảnh đã chuẩn hoá
    confidence: float
    suggested_actions: List[str]
    cropped_image: Optional[np.ndarray] = None  # Ảnh đã chuẩn hoá (512x512)

class FaceQualityChecker:
    def __init__(self):
        self.mp_face = mp.solutions.face_mesh

        # Ngưỡng sau khi đã chuẩn hoá canvas
        self.MAX_YAW_ANGLE = 8.0
        self.MAX_PITCH_ANGLE = 8.0
        self.MAX_ROLL_ANGLE = 5.0

        # Tỉ lệ IPD mong muốn trên ảnh chuẩn hoá
        self.TARGET_IPD_RATIO = 0.31
        self.IPD_MIN, self.IPD_MAX = 0.28, 0.35

        # Giới hạn zoom: nếu scale quá lớn/nhỏ coi là chụp quá gần/xa
        self.MIN_SCALE = 0.6
        self.MAX_SCALE = 1.6

        # Mediapipe
        self.MIN_DET_CONF = 0.7

        # Kích thước canvas chuẩn
        self.CROP_SIZE = (512, 512)

        # Padding khi cắt vùng mặt
        self.PADDING_RATIO = 0.30

        # Biến tạm
        self._last_scale: float = 1.0
        self._last_landmarks = None
    def _apply_affine(self, M, p):
        x = M[0,0]*p[0] + M[0,1]*p[1] + M[0,2]
        y = M[1,0]*p[0] + M[1,1]*p[1] + M[1,2]
        return np.array([x, y], dtype=np.float32)

    def _normalize_canvas(self, img, landmarks) -> np.ndarray:
        H, W = self.CROP_SIZE[1], self.CROP_SIZE[0]
        h0, w0 = img.shape[:2]

        # tâm mắt (0..1) -> pixel
        (lx, ly), (rx, ry), _ = self._eye_centers(landmarks)
        pL = np.array([lx*w0, ly*h0], dtype=np.float32)
        pR = np.array([rx*w0, ry*h0], dtype=np.float32)
        pMid = (pL + pR) / 2

        # xoay cho đường mắt nằm ngang
        ang = math.degrees(math.atan2(pR[1]-pL[1], pR[0]-pL[0]))
        Mrot = cv2.getRotationMatrix2D(tuple(pMid), ang, 1.0)
        img_rot = cv2.warpAffine(img, Mrot, (w0, h0),
                                flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)

        # xoay vị trí miệng để dùng làm anchor
        mouth = np.array([landmarks[61].x*w0, landmarks[61].y*h0], dtype=np.float32)
        mouth = self._apply_affine(Mrot, mouth)

        # scale theo IPD -> mục tiêu ~0.31W
        ipd_px = float(np.hypot(*(pR - pL)))
        scale = (self.TARGET_IPD_RATIO * W) / max(ipd_px, 1e-6)
        self._last_scale = float(scale)
        img_s = cv2.resize(img_rot, None, fx=scale, fy=scale,
                        interpolation=cv2.INTER_LANCZOS4)

        # toạ độ sau scale
        pMid_s  = pMid * scale
        mouth_s = mouth * scale

        # tịnh tiến: *cùng lúc* mắt (0.40H) và miệng (0.61H)
        target_eye_y   = 0.40 * H
        target_mouth_y = 0.61 * H
        dy_eye   = target_eye_y   - pMid_s[1]
        dy_mouth = target_mouth_y - mouth_s[1]
        dy = 0.6*dy_eye + 0.4*dy_mouth          # trộn trọng số (ưu tiên mắt)
        dx = (W/2) - pMid_s[0]

        Mtrans = np.float32([[1,0,dx],[0,1,dy]])
        canvas = cv2.warpAffine(img_s, Mtrans, (W, H),
                                flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)

        # ép safe margin: mắt ≥8% từ mép trên, miệng ≥8% từ mép dưới
        lm2 = self._detect_landmarks(canvas)
        if lm2:
            eyes_mid_y = (((lm2[468].y + lm2[473].y)/2) if 473 < len(lm2)
                        else (lm2[33].y + lm2[263].y)/2) * H
            mouth_y = ((lm2[61].y + lm2[291].y)/2) * H
            top_need    = max(0, 0.08*H - eyes_mid_y)
            bottom_need = max(0, mouth_y - (1-0.08)*H)
            if top_need > 0 or bottom_need > 0:
                M2 = np.float32([[1,0,0],[0,1, -bottom_need if bottom_need>0 else top_need]])
                canvas = cv2.warpAffine(canvas, M2, (W, H),
                                        flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
        return canvas

    # ------------------ ANALYZE ON NORMALIZED ------------------ #
    def _analyze_cropped_face(self, cropped_img: np.ndarray) -> QualityResult:
        h, w = cropped_img.shape[:2]
        issues: List[str] = []
        tips: List[str] = []

        # Landmarks trên ảnh đã chuẩn
        landmarks = self._detect_landmarks(cropped_img)
        if landmarks is None:
            return self._create_error_result(["Không phát hiện landmarks trên ảnh đã chuẩn"])

        # 1) Pose (PnP)
        face_angles = self._estimate_pose_pnp(landmarks, cropped_img.shape)
        yaw, pitch, roll = face_angles['yaw'], face_angles['pitch'], face_angles['roll']

        if abs(yaw) > self.MAX_YAW_ANGLE:
            issues.append(f"Khuôn mặt nghiêng trái/phải ({yaw:.1f}°)")
            tips.append("Giữ điện thoại thẳng trước mặt, không nghiêng sang trái/phải")
        if abs(pitch) > self.MAX_PITCH_ANGLE:
            issues.append(f"Khuôn mặt cúi/ngẩng quá ({pitch:.1f}°)")
            tips.append("Giữ máy ngang tầm mắt, đừng cúi hoặc ngửa đầu")
        if abs(roll) > self.MAX_ROLL_ANGLE:
            issues.append(f"Khuôn mặt bị xoay ({roll:.1f}°)")
            tips.append("Giữ viền trên màn hình song song đường nối hai mắt")

        # 2) IPD ratio trên canvas (dù đã ép target, vẫn kiểm tra)
        ipd_ratio = self._calculate_pupil_distance_ratio(landmarks)
        if ipd_ratio < self.IPD_MIN:
            issues.append(f"Khuôn mặt quá xa (IPD={ipd_ratio*100:.1f}% bề ngang)")
            tips.append("Đưa máy lại gần ~1 gang tay")
        elif ipd_ratio > self.IPD_MAX:
            issues.append(f"Khuôn mặt quá gần (IPD={ipd_ratio*100:.1f}% bề ngang)")
            tips.append("Đưa máy ra xa hơn một chút")

        # 3) Scale cực đoan (đánh giá khoảng cách chụp)
        if self._last_scale < self.MIN_SCALE:
            issues.append("Ảnh cắt/phóng quá nhỏ (chụp quá xa)")
            tips.append("Đưa máy lại gần để khuôn mặt chiếm ~1/3–1/2 bề ngang")
        elif self._last_scale > self.MAX_SCALE:
            issues.append("Ảnh phóng quá lớn (chụp quá gần)")
            tips.append("Lùi máy ra xa để khuôn mặt không tràn khung")

        # 4) Confidence
        confidence = self._calculate_confidence(face_angles, ipd_ratio, 0)

        is_valid = len(issues) == 0
        if is_valid:
            tips = ["Ảnh OK. Giữ cách chụp này cho các góc khác nếu cần."]

        return QualityResult(
            is_valid=is_valid,
            issues=issues,
            face_angle=face_angles,
            face_size_ratio=float(ipd_ratio),
            confidence=float(confidence),
            suggested_actions=tips
        )

    # ------------------ CONFIDENCE & ERRORS ------------------ #
    def _calculate_confidence(self, face_angles: Dict[str, float],
                              ipd_ratio: float, visibility_issues: int) -> float:
        confidence = 1.0
        angle_penalty = (abs(face_angles['yaw']) + abs(face_angles['pitch']) + abs(face_angles['roll'])) / 100.0
        confidence -= angle_penalty

        if ipd_ratio < self.IPD_MIN or ipd_ratio > self.IPD_MAX:
            confidence -= 0.20

        if self._last_scale < self.MIN_SCALE or self._last_scale > self.MAX_SCALE:
            confidence -= 0.25

        confidence -= visibility_issues * 0.05
        return max(0.0, min(1.0, confidence))

    def _create_error_result(self, issues: List[str]) -> QualityResult:
        return QualityResult(
            is_valid=False,
            issues=issues,
            face_angle={},
            face_size_ratio=0.0,
            confidence=0.0,
            suggested_actions=["Vui lòng thử lại với ảnh khác"]
        )

    # ------------------ PUBLIC PIPELINE ------------------ #
    def process_image(self, img_path: str) -> QualityResult:
        """Pipeline: quality-screen -> crop -> normalize -> analyze"""
        img = cv2.imread(img_path)
        if img is None:
            return self._create_error_result(["Không thể đọc được file ảnh"])

        # 0) Fail-fast chất lượng rẻ (mờ/phơi sáng)
        issues0 = self._fast_quality_screen(img)
        if issues0:
            return self._create_error_result(
                issues0 + ["Chụp nơi sáng tự nhiên, giữ chắc tay 1–2 giây, tắt flash nếu bị lóa"]
            )

        # 1) Crop vùng khuôn mặt
        cropped_img, crop_success, crop_landmarks = self._crop_face_region(img)
        if not crop_success or cropped_img is None:
            return self._create_error_result([
                "Không thể phát hiện khuôn mặt để crop",
                "Đảm bảo khuôn mặt rõ, không bị che và có đủ ánh sáng"
            ])
        self._last_landmarks = crop_landmarks

        # 2) Chuẩn hoá vào canvas (xoay theo mắt, scale theo IPD, đặt anchor)
        normalized = self._normalize_canvas(cropped_img, crop_landmarks)

        # 3) Phân tích chất lượng trên ảnh đã chuẩn
        quality_result = self._analyze_cropped_face(normalized)
        quality_result.cropped_image = normalized
        return quality_result

    # ------------------ FAST SCREEN ------------------ #
    def _fast_quality_screen(self, img: np.ndarray) -> Optional[List[str]]:
        issues = []
        if img.ndim == 3 and img.shape[2] == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img

        # Blur check
        focus = cv2.Laplacian(gray, cv2.CV_64F).var()
        if focus < 120:  # ~720p; nếu ảnh lớn hơn có thể tăng lên 200
            issues.append(f"Ảnh mờ (focus={focus:.0f})")

        # Exposure check
        mean = float(gray.mean())
        pct_black = float((gray < 5).mean() * 100.0)
        pct_white = float((gray > 250).mean() * 100.0)
        if mean < 70 or mean > 190 or pct_black > 3.0 or pct_white > 3.0:
            issues.append("Phơi sáng chưa tốt (quá tối/sáng hoặc nhiều vùng bão hoà)")

        return issues if issues else None

    # ------------------ LANDMARKS & CROP ------------------ #
    def _detect_landmarks(self, img_bgr: np.ndarray):
        with self.mp_face.FaceMesh(
            static_image_mode=True,
            refine_landmarks=True,
            max_num_faces=1,
            min_detection_confidence=self.MIN_DET_CONF
        ) as fm:
            rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            results = fm.process(rgb)
        if results.multi_face_landmarks:
            return results.multi_face_landmarks[0].landmark
        return None

    def _crop_face_region(self, img: np.ndarray) -> Tuple[Optional[np.ndarray], bool, Optional[List]]:
        """Crop vùng mặt (bbox từ vài mốc biên + padding). Không resize về 512 ở bước này."""
        h, w = img.shape[:2]
        landmarks = self._detect_landmarks(img)
        if landmarks is None:
            return None, False, None

        # Các mốc biên/neo
        key_idx = [10, 152, 234, 454, 33, 263]  # trán, cằm, má trái/phải, mắt trái/phải (outer)
        xs = [landmarks[i].x for i in key_idx]
        ys = [landmarks[i].y for i in key_idx]

        x_min, x_max = max(0.0, min(xs)), min(1.0, max(xs))
        y_min, y_max = max(0.0, min(ys)), min(1.0, max(ys))

        face_w = x_max - x_min
        face_h = y_max - y_min

        if face_w <= 0 or face_h <= 0:
            return None, False, None

        pad_x = face_w * self.PADDING_RATIO
        pad_y = face_h * self.PADDING_RATIO

        x1 = int(max(0, (x_min - pad_x) * w))
        x2 = int(min(w, (x_max + pad_x) * w))
        y1 = int(max(0, (y_min - pad_y) * h))
        y2 = int(min(h, (y_max + pad_y) * h))

        cropped = img[y1:y2, x1:x2]
        if cropped.size == 0 or cropped.shape[0] < 20 or cropped.shape[1] < 20:
            return None, False, None

        return cropped, True, landmarks

    # ------------------ EYES & IPD ------------------ #
    def _eye_centers(self, landmarks) -> Tuple[Tuple[float, float], Tuple[float, float], bool]:
        """Trả (Lx,Ly), (Rx,Ry) ở toạ độ chuẩn hoá 0..1; ưu tiên iris; fallback cụm mắt."""
        def avg(points):
            xs = [landmarks[i].x for i in points]
            ys = [landmarks[i].y for i in points]
            return (sum(xs) / len(xs), sum(ys) / len(ys))

        # Thử iris
        try:
            L = (landmarks[468].x, landmarks[468].y)  # left pupil
            R = (landmarks[473].x, landmarks[473].y)  # right pupil
            return L, R, True
        except Exception:
            pass

        # Fallback: cụm quanh mắt
        L = avg([33, 133, 159, 145])       # mắt trái
        R = avg([263, 362, 386, 374])      # mắt phải
        return L, R, False

    def _calculate_pupil_distance_ratio(self, landmarks) -> float:
        """Khoảng cách hai mắt / bề ngang (tỷ lệ, 0..1) theo landmarks chuẩn hoá 0..1."""
        (lx, ly), (rx, ry), _ = self._eye_centers(landmarks)
        return math.hypot(lx - rx, ly - ry)  # vì đã là 0..1 theo W,H, dùng ratio trực tiếp

    # ------------------ POSE ESTIMATION ------------------ #
    def _estimate_pose_pnp(self, landmarks, img_shape) -> Dict[str, float]:
        """Ước lượng yaw/pitch/roll bằng solvePnP với 6 mốc cơ bản."""
        h, w = img_shape[:2]
        idx = dict(L_EYE=33, R_EYE=263, NOSE=1, L_MOUTH=61, R_MOUTH=291, CHIN=152)

        pts2d = np.array([
            [landmarks[idx['L_EYE']].x * w, landmarks[idx['L_EYE']].y * h],
            [landmarks[idx['R_EYE']].x * w, landmarks[idx['R_EYE']].y * h],
            [landmarks[idx['NOSE']].x * w,  landmarks[idx['NOSE']].y * h],
            [landmarks[idx['L_MOUTH']].x * w, landmarks[idx['L_MOUTH']].y * h],
            [landmarks[idx['R_MOUTH']].x * w, landmarks[idx['R_MOUTH']].y * h],
            [landmarks[idx['CHIN']].x * w, landmarks[idx['CHIN']].y * h],
        ], dtype=np.float64)

        # Mô hình 3D tương đối (đơn vị tuỳ ý)
        pts3d = np.array([
            [-30,   0, -30],  # L_EYE
            [ 30,   0, -30],  # R_EYE
            [  0,   0,   0],  # NOSE tip
            [-22, -35, -10],  # L_MOUTH
            [ 22, -35, -10],  # R_MOUTH
            [  0, -65,  10],  # CHIN
        ], dtype=np.float64)

        f = 1.2 * w
        K = np.array([[f, 0, w / 2],
                      [0, f, h / 2],
                      [0, 0, 1]], dtype=np.float64)
        dist = np.zeros(5)

        ok, rvec, tvec = cv2.solvePnP(pts3d, pts2d, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            return {'yaw': 0.0, 'pitch': 0.0, 'roll': 0.0}

        R, _ = cv2.Rodrigues(rvec)
        sy = math.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
        yaw = math.degrees(math.atan2(R[2, 0], sy))            # trái/phải
        pitch = math.degrees(math.atan2(-R[2, 1], R[2, 2]))    # cúi/ngẩng
        roll = math.degrees(math.atan2(-R[1, 0], R[0, 0]))     # xoay

        return {'yaw': yaw, 'pitch': pitch, 'roll': roll}


# ------------------ CLI TEST ------------------ #
def test_quality_checker(input_path: str, outdir: Optional[str] = None, basename: Optional[str] = None):
    checker = FaceQualityChecker()
    result = checker.process_image(input_path)

    print("=" * 60)
    print("KẾT QUẢ ĐÁNH GIÁ ẢNH FRONTAL")
    print("=" * 60)
    print(f"Ảnh hợp lệ: {'✅ CÓ' if result.is_valid else '❌ KHÔNG'}")
    print(f"Độ tin cậy: {result.confidence:.2f}")

    if result.face_angle:
        print("\nGóc khuôn mặt (°):")
        print(f"  - Yaw   : {result.face_angle['yaw']:.1f}")
        print(f"  - Pitch : {result.face_angle['pitch']:.1f}")
        print(f"  - Roll  : {result.face_angle['roll']:.1f}")

    print(f"\nIPD ratio: {result.face_size_ratio:.3f} (mong muốn ~{FaceQualityChecker().TARGET_IPD_RATIO:.2f})")

    if result.issues:
        print("\n❌ Vấn đề phát hiện:")
        for it in result.issues:
            print(f"  - {it}")

    if result.suggested_actions:
        print("\n💡 Gợi ý:")
        for tip in result.suggested_actions:
            print(f"  - {tip}")

    if outdir and result.cropped_image is not None:
        os.makedirs(outdir, exist_ok=True)
        if not basename:
            basename = os.path.splitext(os.path.basename(input_path))[0]
        out_path = os.path.join(outdir, f"{basename}_frontal_normalized.png")
        cv2.imwrite(out_path, result.cropped_image)
        print(f"\n📁 Đã lưu ảnh chuẩn hoá: {out_path}")

if __name__ == "__main__":

    import config
    inp = config.INPUT_PATH
    outdir = getattr(config, "OUTPUT_PATH", None)
    name = getattr(config, "FILE_NAME", None)
    test_quality_checker(inp, outdir, name)
