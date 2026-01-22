"""
拼接式USB双目相机支持
适用于输出左右图像拼接在一起的USB双目相机
"""

import cv2
import numpy as np
from typing import Tuple, Optional, List
from .camera_base import (
    CameraBase, CameraState, CameraInfo,
    CameraOpenError, CameraReadError
)


class StereoUSBCamera:
    """
    拼接式USB双目相机
    
    适用于将左右图像水平拼接输出的USB双目相机。
    会自动将拼接图像分割为左右两张图像。
    """
    
    # 常见的拼接双目分辨率（总分辨率 -> 单眼分辨率）
    STEREO_RESOLUTIONS = [
        (3840, 1080),  # 2x 1920x1080
        (2560, 720),   # 2x 1280x720
        (2560, 960),   # 2x 1280x960
        (1280, 480),   # 2x 640x480
        (1280, 400),   # 2x 640x400
    ]
    
    def __init__(
        self,
        device: int = 0,
        resolution: Tuple[int, int] = None,  # None表示自动检测
        swap_left_right: bool = False
    ):
        """
        初始化拼接式双目相机
        
        Args:
            device: USB设备索引
            resolution: 拼接后的总分辨率 (宽, 高)，None表示自动检测最佳双目分辨率
            swap_left_right: 是否交换左右图像
        """
        self._device = device
        self._target_resolution = resolution
        self._swap_left_right = swap_left_right
        
        self._cap: Optional[cv2.VideoCapture] = None
        self._is_opened = False
        
        self._left_frame: Optional[np.ndarray] = None
        self._right_frame: Optional[np.ndarray] = None
    
    @staticmethod
    def list_available_cameras(max_index: int = 10) -> List[dict]:
        """
        列出可用的相机设备，并检测是否可能是拼接式双目相机
        
        Returns:
            List[dict]: 相机信息列表
        """
        cameras = []
        for i in range(max_index):
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                ret, frame = cap.read()
                if ret and frame is not None:
                    h, w = frame.shape[:2]
                    is_stereo = w >= h * 1.8  # 宽度是高度的1.8倍以上可能是拼接双目
                    cameras.append({
                        'index': i,
                        'resolution': (w, h),
                        'is_likely_stereo': is_stereo,
                        'single_eye_resolution': (w // 2, h) if is_stereo else (w, h)
                    })
                cap.release()
        return cameras
    
    @property
    def is_opened(self) -> bool:
        """检查是否已打开"""
        return self._is_opened
    
    def open(self) -> bool:
        """打开相机"""
        if self._is_opened:
            return True
        
        try:
            # 尝试使用V4L2后端
            self._cap = cv2.VideoCapture(self._device, cv2.CAP_V4L2)
            if not self._cap.isOpened():
                self._cap = cv2.VideoCapture(self._device)
            
            if not self._cap.isOpened():
                raise CameraOpenError(f"无法打开相机设备: {self._device}")
            
            # 禁用自动对焦
            self._cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
            
            # 如果指定了分辨率，直接使用
            if self._target_resolution:
                width, height = self._target_resolution
                self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            else:
                # 自动检测最佳双目分辨率
                self._target_resolution = self._detect_best_stereo_resolution()
                if self._target_resolution is None:
                    raise CameraOpenError("无法检测到合适的双目分辨率，请确认这是拼接式双目相机")
            
            # 验证是否能读取
            ret, frame = self._cap.read()
            if not ret or frame is None:
                raise CameraOpenError("相机已打开但无法读取图像")
            
            actual_h, actual_w = frame.shape[:2]
            is_stereo = actual_w > actual_h * 1.5
            if not is_stereo:
                print(f"警告: 当前分辨率 {actual_w}x{actual_h} 看起来不像是拼接双目模式")
            
            print(f"拼接式双目相机已打开: 总分辨率 {actual_w}x{actual_h}, 单眼 {actual_w//2}x{actual_h}")
            
            self._is_opened = True
            return True
            
        except Exception as e:
            if self._cap:
                self._cap.release()
                self._cap = None
            raise CameraOpenError(f"打开拼接式双目相机失败: {e}")
    
    def _detect_best_stereo_resolution(self) -> Optional[Tuple[int, int]]:
        """自动检测最佳双目分辨率"""
        if self._cap is None:
            return None
        
        print("正在检测双目分辨率...")
        
        # 按优先级测试各种双目分辨率
        for target_w, target_h in self.STEREO_RESOLUTIONS:
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, target_w)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, target_h)
            
            ret, frame = self._cap.read()
            if ret and frame is not None:
                actual_h, actual_w = frame.shape[:2]
                # 检查是否是双目分辨率（宽度是高度的1.5倍以上）
                if actual_w == target_w and actual_h == target_h and actual_w > actual_h * 1.5:
                    print(f"检测到双目分辨率: {actual_w}x{actual_h} (单眼 {actual_w//2}x{actual_h})")
                    return (actual_w, actual_h)
        
        # 如果没有找到预设的双目分辨率，尝试读取当前分辨率
        ret, frame = self._cap.read()
        if ret and frame is not None:
            actual_h, actual_w = frame.shape[:2]
            if actual_w > actual_h * 1.5:
                print(f"使用当前双目分辨率: {actual_w}x{actual_h}")
                return (actual_w, actual_h)
        
        return None
    
    def close(self) -> None:
        """关闭相机"""
        if self._cap:
            self._cap.release()
            self._cap = None
        self._is_opened = False
        self._left_frame = None
        self._right_frame = None
    
    def read(self) -> Tuple[bool, Optional[np.ndarray], Optional[np.ndarray]]:
        """
        读取一对立体图像
        
        Returns:
            Tuple[bool, Optional[np.ndarray], Optional[np.ndarray]]: 
                (是否成功, 左图像, 右图像)
        """
        if not self._is_opened or self._cap is None:
            return False, None, None
        
        ret, frame = self._cap.read()
        
        if not ret or frame is None:
            return False, None, None
        
        h, w = frame.shape[:2]
        mid = w // 2
        
        # 分割左右图像
        left_img = frame[:, :mid].copy()
        right_img = frame[:, mid:].copy()
        
        # 是否交换左右
        if self._swap_left_right:
            left_img, right_img = right_img, left_img
        
        self._left_frame = left_img
        self._right_frame = right_img
        
        return True, left_img, right_img
    
    def read_combined(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        读取原始拼接图像
        
        Returns:
            Tuple[bool, Optional[np.ndarray]]: (是否成功, 拼接图像)
        """
        if not self._is_opened or self._cap is None:
            return False, None
        
        ret, frame = self._cap.read()
        return ret, frame
    
    def get_resolution(self) -> Tuple[int, int]:
        """获取单眼分辨率"""
        if self._cap and self._cap.isOpened():
            width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            return (width // 2, height)
        return (self._target_resolution[0] // 2, self._target_resolution[1])
    
    def get_combined_resolution(self) -> Tuple[int, int]:
        """获取拼接后的总分辨率"""
        if self._cap and self._cap.isOpened():
            width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            return (width, height)
        return self._target_resolution
    
    def set_resolution(self, single_eye_width: int, height: int) -> bool:
        """
        设置分辨率
        
        Args:
            single_eye_width: 单眼图像宽度
            height: 图像高度
        """
        combined_width = single_eye_width * 2
        self._target_resolution = (combined_width, height)
        
        if self._cap and self._cap.isOpened():
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, combined_width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            
            actual_width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            return actual_width == combined_width and actual_height == height
        
        return True
    
    def set_swap_left_right(self, swap: bool):
        """设置是否交换左右图像"""
        self._swap_left_right = swap
    
    def set_exposure(self, exposure: float) -> bool:
        """设置曝光"""
        if self._cap and self._cap.isOpened():
            self._cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
            return self._cap.set(cv2.CAP_PROP_EXPOSURE, exposure)
        return False
    
    def __enter__(self):
        """上下文管理器入口"""
        self.open()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器退出"""
        self.close()
        return False
