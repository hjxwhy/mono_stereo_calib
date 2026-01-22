"""
相机抽象基类
定义所有相机实现必须遵循的接口
"""

from abc import ABC, abstractmethod
from typing import Tuple, Optional, Dict, Any
from dataclasses import dataclass
from enum import Enum
import numpy as np


class CameraState(Enum):
    """相机状态枚举"""
    CLOSED = "closed"
    OPENING = "opening"
    OPENED = "opened"
    STREAMING = "streaming"
    ERROR = "error"


@dataclass
class CameraInfo:
    """相机信息数据类"""
    name: str
    device_id: str
    resolution: Tuple[int, int]
    fps: float
    is_color: bool = True
    extra_info: Optional[Dict[str, Any]] = None


class CameraBase(ABC):
    """
    相机抽象基类
    
    所有相机实现（USB、工业相机等）都必须继承此类并实现抽象方法。
    提供统一的接口以便于在不同相机类型之间切换。
    """
    
    def __init__(self):
        self._state = CameraState.CLOSED
        self._info: Optional[CameraInfo] = None
        self._last_frame: Optional[np.ndarray] = None
        self._frame_count: int = 0
    
    @property
    def state(self) -> CameraState:
        """获取当前相机状态"""
        return self._state
    
    @property
    def is_opened(self) -> bool:
        """检查相机是否已打开"""
        return self._state in (CameraState.OPENED, CameraState.STREAMING)
    
    @property
    def info(self) -> Optional[CameraInfo]:
        """获取相机信息"""
        return self._info
    
    @property
    def frame_count(self) -> int:
        """获取已读取的帧数"""
        return self._frame_count
    
    @abstractmethod
    def open(self) -> bool:
        """
        打开相机
        
        Returns:
            bool: 成功返回True，失败返回False
        """
        pass
    
    @abstractmethod
    def close(self) -> None:
        """关闭相机并释放资源"""
        pass
    
    @abstractmethod
    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        读取一帧图像
        
        Returns:
            Tuple[bool, Optional[np.ndarray]]: (是否成功, 图像数据)
            图像格式为BGR，shape为(H, W, 3)
        """
        pass
    
    @abstractmethod
    def get_resolution(self) -> Tuple[int, int]:
        """
        获取当前分辨率
        
        Returns:
            Tuple[int, int]: (宽度, 高度)
        """
        pass
    
    @abstractmethod
    def set_resolution(self, width: int, height: int) -> bool:
        """
        设置分辨率
        
        Args:
            width: 图像宽度
            height: 图像高度
            
        Returns:
            bool: 设置成功返回True
        """
        pass
    
    def get_last_frame(self) -> Optional[np.ndarray]:
        """获取最后读取的帧（不会触发新的读取）"""
        return self._last_frame
    
    def __enter__(self):
        """上下文管理器入口"""
        self.open()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器退出"""
        self.close()
        return False
    
    def __repr__(self) -> str:
        info_str = f"info={self._info}" if self._info else "info=None"
        return f"{self.__class__.__name__}(state={self._state.value}, {info_str})"


class CameraError(Exception):
    """相机相关异常"""
    pass


class CameraOpenError(CameraError):
    """相机打开失败异常"""
    pass


class CameraReadError(CameraError):
    """相机读取失败异常"""
    pass
