"""
USB摄像头实现
基于OpenCV VideoCapture封装
"""

import cv2
import numpy as np
from typing import Tuple, Optional, List, Union
from .camera_base import (
    CameraBase, CameraState, CameraInfo,
    CameraOpenError, CameraReadError
)


class USBCamera(CameraBase):
    """
    USB摄像头类
    
    封装cv2.VideoCapture，提供统一的相机接口。
    支持通过设备索引或设备路径打开相机。
    """
    
    def __init__(self, device: Union[int, str] = 0):
        """
        初始化USB摄像头
        
        Args:
            device: 设备索引(int)或设备路径(str)，默认为0
        """
        super().__init__()
        self._device = device
        self._cap: Optional[cv2.VideoCapture] = None
        self._target_resolution: Optional[Tuple[int, int]] = None
    
    @staticmethod
    def list_available_cameras(max_index: int = 10) -> List[int]:
        """
        列出可用的摄像头设备索引
        
        Args:
            max_index: 最大扫描索引
            
        Returns:
            List[int]: 可用设备索引列表
        """
        available = []
        for i in range(max_index):
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                ret, _ = cap.read()
                if ret:
                    available.append(i)
                cap.release()
        return available
    
    def open(self) -> bool:
        """
        打开摄像头
        
        Returns:
            bool: 成功返回True
        """
        if self.is_opened:
            return True
        
        self._state = CameraState.OPENING
        
        try:
            # 根据设备类型选择后端
            if isinstance(self._device, int):
                # Linux上优先使用V4L2
                self._cap = cv2.VideoCapture(self._device, cv2.CAP_V4L2)
                if not self._cap.isOpened():
                    # 回退到默认后端
                    self._cap = cv2.VideoCapture(self._device)
            else:
                self._cap = cv2.VideoCapture(self._device)
            
            if not self._cap.isOpened():
                self._state = CameraState.ERROR
                raise CameraOpenError(f"无法打开相机设备: {self._device}")
            
            # 设置目标分辨率（如果有）
            if self._target_resolution:
                self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._target_resolution[0])
                self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._target_resolution[1])
            
            # 禁用自动对焦（如果支持）
            self._cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
            
            # 获取实际分辨率
            width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = self._cap.get(cv2.CAP_PROP_FPS)
            
            # 创建相机信息
            self._info = CameraInfo(
                name=f"USB Camera {self._device}",
                device_id=str(self._device),
                resolution=(width, height),
                fps=fps if fps > 0 else 30.0,
                is_color=True
            )
            
            self._state = CameraState.OPENED
            self._frame_count = 0
            return True
            
        except Exception as e:
            self._state = CameraState.ERROR
            if self._cap:
                self._cap.release()
                self._cap = None
            raise CameraOpenError(f"打开相机失败: {e}")
    
    def close(self) -> None:
        """关闭摄像头"""
        if self._cap:
            self._cap.release()
            self._cap = None
        self._state = CameraState.CLOSED
        self._last_frame = None
    
    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        读取一帧图像
        
        Returns:
            Tuple[bool, Optional[np.ndarray]]: (是否成功, BGR图像)
        """
        if not self.is_opened or self._cap is None:
            return False, None
        
        self._state = CameraState.STREAMING
        
        ret, frame = self._cap.read()
        
        if ret and frame is not None:
            self._last_frame = frame.copy()
            self._frame_count += 1
            return True, frame
        else:
            return False, None
    
    def get_resolution(self) -> Tuple[int, int]:
        """获取当前分辨率"""
        if self._cap and self._cap.isOpened():
            width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            return (width, height)
        elif self._info:
            return self._info.resolution
        return (0, 0)
    
    def set_resolution(self, width: int, height: int) -> bool:
        """
        设置分辨率
        
        Args:
            width: 图像宽度
            height: 图像高度
            
        Returns:
            bool: 设置成功返回True
        """
        self._target_resolution = (width, height)
        
        if self._cap and self._cap.isOpened():
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            
            # 验证设置是否成功
            actual_width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            if self._info:
                self._info.resolution = (actual_width, actual_height)
            
            return actual_width == width and actual_height == height
        
        return True  # 相机未打开时先保存，打开时应用
    
    def set_fps(self, fps: float) -> bool:
        """
        设置帧率
        
        Args:
            fps: 目标帧率
            
        Returns:
            bool: 设置成功返回True
        """
        if self._cap and self._cap.isOpened():
            self._cap.set(cv2.CAP_PROP_FPS, fps)
            actual_fps = self._cap.get(cv2.CAP_PROP_FPS)
            if self._info:
                self._info.fps = actual_fps
            return abs(actual_fps - fps) < 1.0
        return False
    
    def set_exposure(self, exposure: float) -> bool:
        """
        设置曝光时间
        
        Args:
            exposure: 曝光值（负值通常表示自动曝光）
            
        Returns:
            bool: 设置成功返回True
        """
        if self._cap and self._cap.isOpened():
            # 先关闭自动曝光
            self._cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)  # 手动模式
            return self._cap.set(cv2.CAP_PROP_EXPOSURE, exposure)
        return False
    
    def set_auto_exposure(self, enabled: bool) -> bool:
        """
        设置自动曝光
        
        Args:
            enabled: 是否启用自动曝光
            
        Returns:
            bool: 设置成功返回True
        """
        if self._cap and self._cap.isOpened():
            value = 0.75 if enabled else 0.25  # V4L2约定
            return self._cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, value)
        return False
    
    def get_property(self, prop_id: int) -> float:
        """获取相机属性"""
        if self._cap and self._cap.isOpened():
            return self._cap.get(prop_id)
        return -1.0
    
    def set_property(self, prop_id: int, value: float) -> bool:
        """设置相机属性"""
        if self._cap and self._cap.isOpened():
            return self._cap.set(prop_id, value)
        return False
