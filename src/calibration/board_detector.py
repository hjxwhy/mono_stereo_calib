"""
标定板检测模块
支持棋盘格、圆形标定板和ChArUco标定板
"""

import cv2
import numpy as np
from enum import Enum
from typing import Tuple, Optional, List, Dict, Any
from dataclasses import dataclass


class BoardType(Enum):
    """标定板类型"""
    CHESSBOARD = "chessboard"
    CIRCLES = "circles"
    ASYMMETRIC_CIRCLES = "asymmetric_circles"
    CHARUCO = "charuco"


@dataclass
class DetectionResult:
    """检测结果数据类"""
    success: bool
    corners: Optional[np.ndarray]  # shape: (N, 1, 2)
    ids: Optional[np.ndarray] = None  # ChArUco专用
    board_area: float = 0.0  # 标定板在图像中的面积
    center: Tuple[float, float] = (0.0, 0.0)  # 标定板中心位置
    
    @property
    def corner_count(self) -> int:
        """返回检测到的角点数量"""
        if self.corners is None:
            return 0
        return len(self.corners)


class BoardDetector:
    """
    标定板检测器
    
    支持多种类型的标定板检测，提供统一的接口。
    """
    
    # ArUco字典映射
    ARUCO_DICT_MAP = {
        "DICT_4X4_50": cv2.aruco.DICT_4X4_50,
        "DICT_4X4_100": cv2.aruco.DICT_4X4_100,
        "DICT_4X4_250": cv2.aruco.DICT_4X4_250,
        "DICT_4X4_1000": cv2.aruco.DICT_4X4_1000,
        "DICT_5X5_50": cv2.aruco.DICT_5X5_50,
        "DICT_5X5_100": cv2.aruco.DICT_5X5_100,
        "DICT_5X5_250": cv2.aruco.DICT_5X5_250,
        "DICT_5X5_1000": cv2.aruco.DICT_5X5_1000,
        "DICT_6X6_50": cv2.aruco.DICT_6X6_50,
        "DICT_6X6_100": cv2.aruco.DICT_6X6_100,
        "DICT_6X6_250": cv2.aruco.DICT_6X6_250,
        "DICT_6X6_1000": cv2.aruco.DICT_6X6_1000,
        "DICT_7X7_50": cv2.aruco.DICT_7X7_50,
        "DICT_7X7_100": cv2.aruco.DICT_7X7_100,
        "DICT_7X7_250": cv2.aruco.DICT_7X7_250,
        "DICT_7X7_1000": cv2.aruco.DICT_7X7_1000,
    }
    
    def __init__(
        self,
        board_type: BoardType = BoardType.CHESSBOARD,
        pattern_size: Tuple[int, int] = (9, 6),
        square_size: float = 25.0,
        marker_length: float = 18.0,
        aruco_dict: str = "DICT_6X6_250"
    ):
        """
        初始化检测器
        
        Args:
            board_type: 标定板类型
            pattern_size: 内部角点数 (columns, rows)
            square_size: 棋盘格/ChArUco方格边长 (mm)
            marker_length: ChArUco标记边长 (mm)
            aruco_dict: ArUco字典名称
        """
        self.board_type = board_type
        self.pattern_size = pattern_size
        self.square_size = square_size
        self.marker_length = marker_length
        self.aruco_dict_name = aruco_dict
        
        # 初始化ChArUco相关对象
        self._aruco_dict = None
        self._charuco_board = None
        self._aruco_detector = None
        
        if board_type == BoardType.CHARUCO:
            self._init_charuco()
        
        # 生成物体坐标点
        self._object_points = self._generate_object_points()
        
        # 角点检测参数
        self._subpix_criteria = (
            cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
            30, 0.001
        )
        self._subpix_winsize = (11, 11)
    
    def _init_charuco(self):
        """初始化ChArUco标定板"""
        if self.aruco_dict_name not in self.ARUCO_DICT_MAP:
            raise ValueError(f"未知的ArUco字典: {self.aruco_dict_name}")
        
        self._aruco_dict = cv2.aruco.getPredefinedDictionary(
            self.ARUCO_DICT_MAP[self.aruco_dict_name]
        )
        
        # 创建ChArUco标定板
        self._charuco_board = cv2.aruco.CharucoBoard(
            self.pattern_size,
            self.square_size / 1000.0,  # 转换为米
            self.marker_length / 1000.0,
            self._aruco_dict
        )
        
        # 创建检测器
        detector_params = cv2.aruco.DetectorParameters()
        self._aruco_detector = cv2.aruco.ArucoDetector(
            self._aruco_dict, detector_params
        )
    
    def _generate_object_points(self) -> np.ndarray:
        """生成3D物体坐标点"""
        cols, rows = self.pattern_size
        
        if self.board_type == BoardType.ASYMMETRIC_CIRCLES:
            # 非对称圆形标定板
            objp = np.zeros((cols * rows, 3), np.float32)
            for i in range(rows):
                for j in range(cols):
                    objp[i * cols + j] = [
                        (2 * j + i % 2) * self.square_size,
                        i * self.square_size,
                        0
                    ]
        else:
            # 棋盘格、对称圆形、ChArUco
            objp = np.zeros((cols * rows, 3), np.float32)
            objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
            objp *= self.square_size
        
        return objp
    
    @property
    def object_points(self) -> np.ndarray:
        """获取物体坐标点"""
        return self._object_points.copy()
    
    def detect(self, image: np.ndarray) -> DetectionResult:
        """
        检测标定板角点
        
        Args:
            image: BGR或灰度图像
            
        Returns:
            DetectionResult: 检测结果
        """
        # 转换为灰度图
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        if self.board_type == BoardType.CHESSBOARD:
            return self._detect_chessboard(gray)
        elif self.board_type == BoardType.CIRCLES:
            return self._detect_circles(gray, symmetric=True)
        elif self.board_type == BoardType.ASYMMETRIC_CIRCLES:
            return self._detect_circles(gray, symmetric=False)
        elif self.board_type == BoardType.CHARUCO:
            return self._detect_charuco(gray)
        else:
            return DetectionResult(success=False, corners=None)
    
    def _detect_chessboard(self, gray: np.ndarray) -> DetectionResult:
        """检测棋盘格"""
        flags = (
            cv2.CALIB_CB_ADAPTIVE_THRESH +
            cv2.CALIB_CB_NORMALIZE_IMAGE +
            cv2.CALIB_CB_FAST_CHECK
        )
        
        ret, corners = cv2.findChessboardCorners(
            gray, self.pattern_size, flags=flags
        )
        
        if ret and corners is not None:
            # 亚像素级优化
            corners = cv2.cornerSubPix(
                gray, corners,
                self._subpix_winsize, (-1, -1),
                self._subpix_criteria
            )
            
            area = self._compute_board_area(corners)
            center = self._compute_board_center(corners)
            
            return DetectionResult(
                success=True,
                corners=corners,
                board_area=area,
                center=center
            )
        
        return DetectionResult(success=False, corners=None)
    
    def _detect_circles(self, gray: np.ndarray, symmetric: bool) -> DetectionResult:
        """检测圆形标定板"""
        flags = cv2.CALIB_CB_SYMMETRIC_GRID if symmetric else cv2.CALIB_CB_ASYMMETRIC_GRID
        
        ret, corners = cv2.findCirclesGrid(
            gray, self.pattern_size, flags=flags
        )
        
        if ret and corners is not None:
            area = self._compute_board_area(corners)
            center = self._compute_board_center(corners)
            
            return DetectionResult(
                success=True,
                corners=corners,
                board_area=area,
                center=center
            )
        
        return DetectionResult(success=False, corners=None)
    
    def _detect_charuco(self, gray: np.ndarray) -> DetectionResult:
        """检测ChArUco标定板"""
        if self._aruco_detector is None or self._charuco_board is None:
            return DetectionResult(success=False, corners=None)
        
        # 首先检测ArUco标记
        marker_corners, marker_ids, rejected = self._aruco_detector.detectMarkers(gray)
        
        if marker_ids is None or len(marker_ids) < 4:
            return DetectionResult(success=False, corners=None)
        
        # 插值获取ChArUco角点
        ret, charuco_corners, charuco_ids = cv2.aruco.interpolateCornersCharuco(
            marker_corners, marker_ids, gray, self._charuco_board
        )
        
        if ret > 4 and charuco_corners is not None:
            area = self._compute_board_area(charuco_corners)
            center = self._compute_board_center(charuco_corners)
            
            return DetectionResult(
                success=True,
                corners=charuco_corners,
                ids=charuco_ids,
                board_area=area,
                center=center
            )
        
        return DetectionResult(success=False, corners=None)
    
    def _compute_board_area(self, corners: np.ndarray) -> float:
        """计算标定板在图像中的面积"""
        if corners is None or len(corners) < 4:
            return 0.0
        
        # 获取角点的包围盒
        pts = corners.reshape(-1, 2)
        hull = cv2.convexHull(pts.astype(np.float32))
        area = cv2.contourArea(hull)
        
        return float(area)
    
    def _compute_board_center(self, corners: np.ndarray) -> Tuple[float, float]:
        """计算标定板中心位置"""
        if corners is None or len(corners) == 0:
            return (0.0, 0.0)
        
        pts = corners.reshape(-1, 2)
        center_x = float(np.mean(pts[:, 0]))
        center_y = float(np.mean(pts[:, 1]))
        
        return (center_x, center_y)
    
    def draw_corners(
        self,
        image: np.ndarray,
        result: DetectionResult,
        draw_ids: bool = True
    ) -> np.ndarray:
        """
        在图像上绘制检测到的角点
        
        Args:
            image: BGR图像
            result: 检测结果
            draw_ids: 是否绘制ID（ChArUco专用）
            
        Returns:
            绘制后的图像
        """
        output = image.copy()
        
        if not result.success or result.corners is None:
            return output
        
        if self.board_type == BoardType.CHARUCO:
            if result.ids is not None:
                cv2.aruco.drawDetectedCornersCharuco(
                    output, result.corners, result.ids
                )
        else:
            cv2.drawChessboardCorners(
                output, self.pattern_size, result.corners, result.success
            )
        
        # 绘制中心点
        cx, cy = result.center
        cv2.circle(output, (int(cx), int(cy)), 10, (0, 255, 255), 2)
        cv2.circle(output, (int(cx), int(cy)), 3, (0, 255, 255), -1)
        
        return output
    
    def get_object_points_for_result(self, result: DetectionResult) -> np.ndarray:
        """
        根据检测结果获取对应的物体坐标点
        
        对于ChArUco，需要根据检测到的ID筛选对应的物体点
        """
        if self.board_type == BoardType.CHARUCO and result.ids is not None:
            # ChArUco: 根据检测到的ID获取对应的物体点
            obj_points = self._charuco_board.getChessboardCorners()
            return obj_points[result.ids.flatten()]
        else:
            return self._object_points.copy()
    
    def update_config(
        self,
        board_type: Optional[BoardType] = None,
        pattern_size: Optional[Tuple[int, int]] = None,
        square_size: Optional[float] = None,
        marker_length: Optional[float] = None,
        aruco_dict: Optional[str] = None
    ):
        """更新检测器配置"""
        if board_type is not None:
            self.board_type = board_type
        if pattern_size is not None:
            self.pattern_size = pattern_size
        if square_size is not None:
            self.square_size = square_size
        if marker_length is not None:
            self.marker_length = marker_length
        if aruco_dict is not None:
            self.aruco_dict_name = aruco_dict
        
        # 重新初始化
        if self.board_type == BoardType.CHARUCO:
            self._init_charuco()
        
        self._object_points = self._generate_object_points()
    
    @staticmethod
    def generate_board_image(
        board_type: BoardType,
        pattern_size: Tuple[int, int],
        square_size_px: int = 50,
        aruco_dict: str = "DICT_6X6_250"
    ) -> np.ndarray:
        """
        生成标定板图像（用于打印）
        
        Args:
            board_type: 标定板类型
            pattern_size: 内部角点数 (columns, rows)
            square_size_px: 每个方格的像素大小
            aruco_dict: ArUco字典名称
            
        Returns:
            标定板图像
        """
        cols, rows = pattern_size
        
        if board_type == BoardType.CHESSBOARD:
            # 棋盘格需要比角点数多1
            board_cols = cols + 1
            board_rows = rows + 1
            
            img = np.zeros(
                (board_rows * square_size_px, board_cols * square_size_px),
                dtype=np.uint8
            )
            
            for i in range(board_rows):
                for j in range(board_cols):
                    if (i + j) % 2 == 0:
                        y1 = i * square_size_px
                        y2 = (i + 1) * square_size_px
                        x1 = j * square_size_px
                        x2 = (j + 1) * square_size_px
                        img[y1:y2, x1:x2] = 255
            
            return img
        
        elif board_type == BoardType.CHARUCO:
            if aruco_dict not in BoardDetector.ARUCO_DICT_MAP:
                raise ValueError(f"未知的ArUco字典: {aruco_dict}")
            
            dictionary = cv2.aruco.getPredefinedDictionary(
                BoardDetector.ARUCO_DICT_MAP[aruco_dict]
            )
            board = cv2.aruco.CharucoBoard(
                pattern_size,
                square_size_px,
                int(square_size_px * 0.75),
                dictionary
            )
            
            img_size = (cols * square_size_px, rows * square_size_px)
            img = board.generateImage(img_size)
            
            return img
        
        else:
            raise NotImplementedError(f"暂不支持生成 {board_type.value} 类型的标定板图像")
