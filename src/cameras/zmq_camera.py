"""
ZMQ Camera - 通过ZMQ网络接收双目图像
"""

import cv2
import zmq
import numpy as np
import threading
from typing import Optional, Tuple
from .camera_base import CameraBase, CameraState


class ZMQStereoCamera(CameraBase):
    """
    通过ZMQ接收双目图像的相机类
    
    图像格式：左右图像水平拼接的JPEG编码
    """
    
    def __init__(
        self,
        server_address: str = "127.0.0.1",
        port: int = 5555,
        timeout_ms: int = 1000
    ):
        """
        初始化ZMQ双目相机
        
        Args:
            server_address: ZMQ服务器地址
            port: ZMQ端口号
            timeout_ms: 接收超时时间（毫秒）
        """
        super().__init__()
        self._server_address = server_address
        self._port = port
        self._timeout_ms = timeout_ms
        
        self._context: Optional[zmq.Context] = None
        self._socket: Optional[zmq.Socket] = None
        
        self._left_frame: Optional[np.ndarray] = None
        self._right_frame: Optional[np.ndarray] = None
        self._frame_lock = threading.Lock()
        
        self._resolution: Optional[Tuple[int, int]] = None
    
    def open(self) -> bool:
        """打开ZMQ连接"""
        try:
            self._context = zmq.Context()
            self._socket = self._context.socket(zmq.SUB)
            self._socket.connect(f"tcp://{self._server_address}:{self._port}")
            self._socket.setsockopt_string(zmq.SUBSCRIBE, "")
            self._socket.setsockopt(zmq.RCVTIMEO, self._timeout_ms)
            
            # 尝试接收一帧以验证连接
            try:
                message = self._socket.recv()
                frame = self._decode_frame(message)
                if frame is not None:
                    h, w = frame.shape[:2]
                    # 假设是左右拼接的图像
                    self._resolution = (w // 2, h)
                    self._state = CameraState.OPENED
                    print(f"[ZMQ Camera] 连接成功: {self._server_address}:{self._port}")
                    print(f"[ZMQ Camera] 单目分辨率: {self._resolution[0]}x{self._resolution[1]}")
                    return True
            except zmq.Again:
                print(f"[ZMQ Camera] 连接超时，等待服务器...")
                # 即使超时也认为连接成功，可能服务器还没开始发送
                self._state = CameraState.OPENED
                return True
                
        except Exception as e:
            print(f"[ZMQ Camera] 连接失败: {e}")
            self._state = CameraState.ERROR
            return False
        
        return False
    
    def close(self) -> None:
        """关闭ZMQ连接"""
        if self._socket:
            self._socket.close()
            self._socket = None
        if self._context:
            self._context.term()
            self._context = None
        self._state = CameraState.CLOSED
        print("[ZMQ Camera] 连接已关闭")
    
    def read(self) -> Tuple[bool, Optional[np.ndarray], Optional[np.ndarray]]:
        """
        读取一帧双目图像
        
        Returns:
            (success, left_frame, right_frame)
        """
        if not self.is_opened or self._socket is None:
            return False, None, None
        
        try:
            message = self._socket.recv()
            frame = self._decode_frame(message)
            
            if frame is None:
                return False, None, None
            
            h, w = frame.shape[:2]
            mid = w // 2
            
            left_frame = frame[:, :mid].copy()
            right_frame = frame[:, mid:].copy()
            
            with self._frame_lock:
                self._left_frame = left_frame
                self._right_frame = right_frame
            
            return True, left_frame, right_frame
            
        except zmq.Again:
            # 超时
            return False, None, None
        except Exception as e:
            print(f"[ZMQ Camera] 读取错误: {e}")
            return False, None, None
    
    def _decode_frame(self, message: bytes) -> Optional[np.ndarray]:
        """解码JPEG图像"""
        try:
            np_img = np.frombuffer(message, dtype=np.uint8)
            frame = cv2.imdecode(np_img, cv2.IMREAD_COLOR)
            return frame
        except Exception as e:
            print(f"[ZMQ Camera] 解码失败: {e}")
            return None
    
    def get_resolution(self) -> Optional[Tuple[int, int]]:
        """获取单目分辨率"""
        return self._resolution
    
    def set_resolution(self, width: int, height: int) -> bool:
        """
        设置分辨率（ZMQ相机不支持设置分辨率，由服务器决定）
        """
        # ZMQ相机的分辨率由服务器端决定，客户端无法设置
        return False
    
    def get_current_frames(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """获取当前帧（线程安全）"""
        with self._frame_lock:
            left = self._left_frame.copy() if self._left_frame is not None else None
            right = self._right_frame.copy() if self._right_frame is not None else None
        return left, right
    
    @property
    def server_address(self) -> str:
        return self._server_address
    
    @property
    def port(self) -> int:
        return self._port


class ZMQMonoCamera(CameraBase):
    """
    通过ZMQ接收单目图像的相机类
    """
    
    def __init__(
        self,
        server_address: str = "127.0.0.1",
        port: int = 5555,
        timeout_ms: int = 1000
    ):
        super().__init__()
        self._server_address = server_address
        self._port = port
        self._timeout_ms = timeout_ms
        
        self._context: Optional[zmq.Context] = None
        self._socket: Optional[zmq.Socket] = None
        self._resolution: Optional[Tuple[int, int]] = None
    
    def open(self) -> bool:
        """打开ZMQ连接"""
        try:
            self._context = zmq.Context()
            self._socket = self._context.socket(zmq.SUB)
            self._socket.connect(f"tcp://{self._server_address}:{self._port}")
            self._socket.setsockopt_string(zmq.SUBSCRIBE, "")
            self._socket.setsockopt(zmq.RCVTIMEO, self._timeout_ms)
            
            self._state = CameraState.OPENED
            print(f"[ZMQ Mono Camera] 连接成功: {self._server_address}:{self._port}")
            return True
                
        except Exception as e:
            print(f"[ZMQ Mono Camera] 连接失败: {e}")
            self._state = CameraState.ERROR
            return False
    
    def close(self) -> None:
        """关闭ZMQ连接"""
        if self._socket:
            self._socket.close()
            self._socket = None
        if self._context:
            self._context.term()
            self._context = None
        self._state = CameraState.CLOSED
    
    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """读取一帧图像"""
        if not self.is_opened or self._socket is None:
            return False, None
        
        try:
            message = self._socket.recv()
            np_img = np.frombuffer(message, dtype=np.uint8)
            frame = cv2.imdecode(np_img, cv2.IMREAD_COLOR)
            
            if frame is not None:
                self._resolution = (frame.shape[1], frame.shape[0])
                return True, frame
            return False, None
            
        except zmq.Again:
            return False, None
        except Exception as e:
            print(f"[ZMQ Mono Camera] 读取错误: {e}")
            return False, None
    
    def get_resolution(self) -> Optional[Tuple[int, int]]:
        return self._resolution
    
    def set_resolution(self, width: int, height: int) -> bool:
        """
        设置分辨率（ZMQ相机不支持设置分辨率，由服务器决定）
        """
        return False
