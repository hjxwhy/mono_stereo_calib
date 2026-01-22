"""
Intel RealSense相机支持
需要安装pyrealsense2: pip install pyrealsense2
"""

import numpy as np
from typing import Tuple, Optional, List, Dict, Any
import threading

from .camera_base import (
    CameraBase, CameraState, CameraInfo,
    CameraOpenError, CameraReadError
)

# 尝试导入RealSense SDK
_REALSENSE_AVAILABLE = False
try:
    import pyrealsense2 as rs
    _REALSENSE_AVAILABLE = True
except ImportError:
    pass


class RealSenseCamera(CameraBase):
    """
    Intel RealSense相机类
    
    支持D400系列、L500系列等RealSense相机。
    可以获取彩色图像、深度图像或红外图像。
    """
    
    SDK_AVAILABLE = _REALSENSE_AVAILABLE
    
    # 流类型常量
    STREAM_COLOR = "color"
    STREAM_DEPTH = "depth"
    STREAM_INFRARED = "infrared"
    
    def __init__(
        self,
        serial_number: Optional[str] = None,
        stream_type: str = "color",
        resolution: Tuple[int, int] = (1280, 720),
        fps: int = 30
    ):
        """
        初始化RealSense相机
        
        Args:
            serial_number: 设备序列号，None表示使用第一个可用设备
            stream_type: 流类型 - "color", "depth", "infrared"
            resolution: 目标分辨率 (宽, 高)
            fps: 目标帧率
        """
        super().__init__()
        
        if not _REALSENSE_AVAILABLE:
            raise ImportError(
                "pyrealsense2未安装。请运行: pip install pyrealsense2"
            )
        
        self._serial_number = serial_number
        self._stream_type = stream_type
        self._target_resolution = resolution
        self._target_fps = fps
        
        self._pipeline: Optional[rs.pipeline] = None
        self._config: Optional[rs.config] = None
        self._profile = None
        self._align = None
        self._colorizer = None  # 用于深度图可视化
    
    @staticmethod
    def list_available_cameras() -> List[Dict[str, Any]]:
        """
        列出所有可用的RealSense相机
        
        Returns:
            List[Dict]: 相机信息列表
        """
        if not _REALSENSE_AVAILABLE:
            return []
        
        devices = []
        ctx = rs.context()
        
        for dev in ctx.devices:
            info = {
                'serial_number': dev.get_info(rs.camera_info.serial_number),
                'name': dev.get_info(rs.camera_info.name),
                'firmware_version': dev.get_info(rs.camera_info.firmware_version),
                'usb_type': dev.get_info(rs.camera_info.usb_type_descriptor) 
                    if dev.supports(rs.camera_info.usb_type_descriptor) else "N/A"
            }
            devices.append(info)
        
        return devices
    
    @staticmethod
    def get_supported_modes(serial_number: Optional[str] = None) -> Dict[str, List]:
        """
        获取相机支持的分辨率和帧率
        
        Args:
            serial_number: 设备序列号
            
        Returns:
            Dict: 各流类型支持的模式
        """
        if not _REALSENSE_AVAILABLE:
            return {}
        
        modes = {'color': [], 'depth': [], 'infrared': []}
        ctx = rs.context()
        
        for dev in ctx.devices:
            if serial_number and dev.get_info(rs.camera_info.serial_number) != serial_number:
                continue
            
            for sensor in dev.sensors:
                for profile in sensor.get_stream_profiles():
                    vp = profile.as_video_stream_profile()
                    stream_type = profile.stream_type()
                    
                    mode = {
                        'width': vp.width(),
                        'height': vp.height(),
                        'fps': vp.fps(),
                        'format': str(profile.format())
                    }
                    
                    if stream_type == rs.stream.color:
                        if mode not in modes['color']:
                            modes['color'].append(mode)
                    elif stream_type == rs.stream.depth:
                        if mode not in modes['depth']:
                            modes['depth'].append(mode)
                    elif stream_type == rs.stream.infrared:
                        if mode not in modes['infrared']:
                            modes['infrared'].append(mode)
            break
        
        return modes
    
    def open(self) -> bool:
        """打开相机"""
        if self.is_opened:
            return True
        
        self._state = CameraState.OPENING
        
        try:
            self._pipeline = rs.pipeline()
            self._config = rs.config()
            
            # 如果指定了序列号，则配置特定设备
            if self._serial_number:
                self._config.enable_device(self._serial_number)
            
            width, height = self._target_resolution
            
            # 根据流类型配置
            if self._stream_type == self.STREAM_COLOR:
                self._config.enable_stream(
                    rs.stream.color, width, height,
                    rs.format.bgr8, self._target_fps
                )
            elif self._stream_type == self.STREAM_DEPTH:
                self._config.enable_stream(
                    rs.stream.depth, width, height,
                    rs.format.z16, self._target_fps
                )
                self._colorizer = rs.colorizer()
            elif self._stream_type == self.STREAM_INFRARED:
                self._config.enable_stream(
                    rs.stream.infrared, 1, width, height,
                    rs.format.y8, self._target_fps
                )
            
            # 启动流
            self._profile = self._pipeline.start(self._config)
            
            # 获取设备信息
            device = self._profile.get_device()
            serial = device.get_info(rs.camera_info.serial_number)
            name = device.get_info(rs.camera_info.name)
            
            # 获取实际分辨率
            stream_profile = self._profile.get_stream(
                rs.stream.color if self._stream_type == self.STREAM_COLOR else
                rs.stream.depth if self._stream_type == self.STREAM_DEPTH else
                rs.stream.infrared
            )
            video_profile = stream_profile.as_video_stream_profile()
            actual_width = video_profile.width()
            actual_height = video_profile.height()
            actual_fps = video_profile.fps()
            
            # 创建相机信息
            self._info = CameraInfo(
                name=f"{name} ({self._stream_type})",
                device_id=serial,
                resolution=(actual_width, actual_height),
                fps=float(actual_fps),
                is_color=(self._stream_type == self.STREAM_COLOR),
                extra_info={
                    'stream_type': self._stream_type,
                    'firmware': device.get_info(rs.camera_info.firmware_version)
                }
            )
            
            # 等待自动曝光稳定
            for _ in range(30):
                self._pipeline.wait_for_frames()
            
            self._state = CameraState.OPENED
            self._frame_count = 0
            return True
            
        except Exception as e:
            self._state = CameraState.ERROR
            self.close()
            raise CameraOpenError(f"打开RealSense相机失败: {e}")
    
    def close(self) -> None:
        """关闭相机"""
        if self._pipeline:
            try:
                self._pipeline.stop()
            except:
                pass
            self._pipeline = None
        
        self._config = None
        self._profile = None
        self._state = CameraState.CLOSED
        self._last_frame = None
    
    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """读取一帧图像"""
        if not self.is_opened or self._pipeline is None:
            return False, None
        
        self._state = CameraState.STREAMING
        
        try:
            # 等待帧，超时1秒
            frames = self._pipeline.wait_for_frames(timeout_ms=1000)
            
            if self._stream_type == self.STREAM_COLOR:
                color_frame = frames.get_color_frame()
                if not color_frame:
                    return False, None
                frame = np.asanyarray(color_frame.get_data())
                
            elif self._stream_type == self.STREAM_DEPTH:
                depth_frame = frames.get_depth_frame()
                if not depth_frame:
                    return False, None
                # 使用colorizer转换为彩色可视化
                if self._colorizer:
                    colorized = self._colorizer.colorize(depth_frame)
                    frame = np.asanyarray(colorized.get_data())
                else:
                    # 直接获取深度数据并归一化显示
                    depth_data = np.asanyarray(depth_frame.get_data())
                    frame = cv2.normalize(
                        depth_data, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U
                    )
                    frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
                    
            elif self._stream_type == self.STREAM_INFRARED:
                ir_frame = frames.get_infrared_frame()
                if not ir_frame:
                    return False, None
                ir_data = np.asanyarray(ir_frame.get_data())
                frame = cv2.cvtColor(ir_data, cv2.COLOR_GRAY2BGR)
            
            else:
                return False, None
            
            self._last_frame = frame.copy()
            self._frame_count += 1
            return True, frame
            
        except Exception as e:
            return False, None
    
    def get_resolution(self) -> Tuple[int, int]:
        """获取当前分辨率"""
        if self._info:
            return self._info.resolution
        return self._target_resolution
    
    def set_resolution(self, width: int, height: int) -> bool:
        """
        设置分辨率
        
        注意: 需要重新打开相机才能生效
        """
        self._target_resolution = (width, height)
        
        if self.is_opened:
            # 需要重启流
            self.close()
            return self.open()
        
        return True
    
    def get_intrinsics(self) -> Optional[Dict[str, Any]]:
        """
        获取相机内参
        
        Returns:
            Dict: 包含fx, fy, cx, cy, distortion等参数
        """
        if not self.is_opened or self._profile is None:
            return None
        
        try:
            stream = (rs.stream.color if self._stream_type == self.STREAM_COLOR else
                     rs.stream.depth if self._stream_type == self.STREAM_DEPTH else
                     rs.stream.infrared)
            
            stream_profile = self._profile.get_stream(stream)
            intrinsics = stream_profile.as_video_stream_profile().get_intrinsics()
            
            return {
                'width': intrinsics.width,
                'height': intrinsics.height,
                'fx': intrinsics.fx,
                'fy': intrinsics.fy,
                'cx': intrinsics.ppx,
                'cy': intrinsics.ppy,
                'model': str(intrinsics.model),
                'coeffs': list(intrinsics.coeffs)
            }
        except:
            return None
    
    def set_option(self, option_name: str, value: float) -> bool:
        """
        设置相机选项
        
        Args:
            option_name: 选项名称 (如 "exposure", "gain", "laser_power")
            value: 选项值
        """
        if not self.is_opened or self._profile is None:
            return False
        
        option_map = {
            'exposure': rs.option.exposure,
            'gain': rs.option.gain,
            'laser_power': rs.option.laser_power,
            'brightness': rs.option.brightness,
            'contrast': rs.option.contrast,
            'saturation': rs.option.saturation,
            'sharpness': rs.option.sharpness,
            'auto_exposure': rs.option.enable_auto_exposure,
        }
        
        if option_name not in option_map:
            return False
        
        try:
            device = self._profile.get_device()
            for sensor in device.sensors:
                if sensor.supports(option_map[option_name]):
                    sensor.set_option(option_map[option_name], value)
                    return True
        except:
            pass
        
        return False
    
    def get_depth_scale(self) -> float:
        """
        获取深度比例因子
        
        Returns:
            float: 深度值转换为米的比例因子
        """
        if not self.is_opened or self._profile is None:
            return 0.001  # 默认值
        
        try:
            device = self._profile.get_device()
            depth_sensor = device.first_depth_sensor()
            return depth_sensor.get_depth_scale()
        except:
            return 0.001


# 导入cv2用于图像处理
try:
    import cv2
except ImportError:
    pass


class RealSenseStereoCamera:
    """
    RealSense双目红外相机
    
    同时获取左右红外图像，用于双目标定。
    这不是CameraBase的子类，而是一个特殊的双目相机管理器。
    """
    
    SDK_AVAILABLE = _REALSENSE_AVAILABLE
    
    def __init__(
        self,
        serial_number: Optional[str] = None,
        resolution: Tuple[int, int] = (1280, 720),
        fps: int = 30,
        emitter_enabled: bool = False
    ):
        """
        初始化RealSense双目红外相机
        
        Args:
            serial_number: 设备序列号，None表示使用第一个可用设备
            resolution: 目标分辨率 (宽, 高)
            fps: 目标帧率
            emitter_enabled: 是否启用红外发射器（标定时通常关闭以获得更清晰的图像）
        """
        if not _REALSENSE_AVAILABLE:
            raise ImportError(
                "pyrealsense2未安装。请运行: pip install pyrealsense2"
            )
        
        self._serial_number = serial_number
        self._target_resolution = resolution
        self._target_fps = fps
        self._emitter_enabled = emitter_enabled
        
        self._pipeline: Optional[rs.pipeline] = None
        self._config: Optional[rs.config] = None
        self._profile = None
        self._is_opened = False
        
        self._left_frame: Optional[np.ndarray] = None
        self._right_frame: Optional[np.ndarray] = None
    
    @property
    def is_opened(self) -> bool:
        """检查是否已打开"""
        return self._is_opened
    
    def open(self) -> bool:
        """打开双目相机"""
        if self._is_opened:
            return True
        
        try:
            self._pipeline = rs.pipeline()
            self._config = rs.config()
            
            # 如果指定了序列号
            if self._serial_number:
                self._config.enable_device(self._serial_number)
            
            width, height = self._target_resolution
            
            # 启用左右红外流
            self._config.enable_stream(
                rs.stream.infrared, 1,  # 左红外
                width, height,
                rs.format.y8, self._target_fps
            )
            self._config.enable_stream(
                rs.stream.infrared, 2,  # 右红外
                width, height,
                rs.format.y8, self._target_fps
            )
            
            # 启动流
            self._profile = self._pipeline.start(self._config)
            
            # 设置红外发射器
            device = self._profile.get_device()
            depth_sensor = device.first_depth_sensor()
            if depth_sensor.supports(rs.option.emitter_enabled):
                depth_sensor.set_option(
                    rs.option.emitter_enabled, 
                    1 if self._emitter_enabled else 0
                )
            
            # 等待自动曝光稳定
            for _ in range(30):
                self._pipeline.wait_for_frames()
            
            self._is_opened = True
            return True
            
        except Exception as e:
            self.close()
            raise CameraOpenError(f"打开RealSense双目相机失败: {e}")
    
    def close(self) -> None:
        """关闭相机"""
        if self._pipeline:
            try:
                self._pipeline.stop()
            except:
                pass
            self._pipeline = None
        
        self._config = None
        self._profile = None
        self._is_opened = False
        self._left_frame = None
        self._right_frame = None
    
    def read(self) -> Tuple[bool, Optional[np.ndarray], Optional[np.ndarray]]:
        """
        读取一对立体图像
        
        Returns:
            Tuple[bool, Optional[np.ndarray], Optional[np.ndarray]]: 
                (是否成功, 左红外图像, 右红外图像)
                图像格式为BGR（灰度转换后），shape为(H, W, 3)
        """
        if not self._is_opened or self._pipeline is None:
            return False, None, None
        
        try:
            frames = self._pipeline.wait_for_frames(timeout_ms=1000)
            
            # 获取左红外帧
            ir_left_frame = frames.get_infrared_frame(1)
            # 获取右红外帧
            ir_right_frame = frames.get_infrared_frame(2)
            
            if not ir_left_frame or not ir_right_frame:
                return False, None, None
            
            # 转换为numpy数组并转为BGR（为了与其他相机一致）
            left_data = np.asanyarray(ir_left_frame.get_data())
            right_data = np.asanyarray(ir_right_frame.get_data())
            
            left_bgr = cv2.cvtColor(left_data, cv2.COLOR_GRAY2BGR)
            right_bgr = cv2.cvtColor(right_data, cv2.COLOR_GRAY2BGR)
            
            self._left_frame = left_bgr.copy()
            self._right_frame = right_bgr.copy()
            
            return True, left_bgr, right_bgr
            
        except Exception as e:
            return False, None, None
    
    def get_resolution(self) -> Tuple[int, int]:
        """获取分辨率"""
        return self._target_resolution
    
    def get_intrinsics(self) -> Tuple[Optional[Dict], Optional[Dict]]:
        """
        获取左右相机的内参
        
        Returns:
            Tuple[Dict, Dict]: (左相机内参, 右相机内参)
        """
        if not self._is_opened or self._profile is None:
            return None, None
        
        try:
            # 获取左红外内参
            left_stream = self._profile.get_stream(rs.stream.infrared, 1)
            left_intrinsics = left_stream.as_video_stream_profile().get_intrinsics()
            
            left_params = {
                'width': left_intrinsics.width,
                'height': left_intrinsics.height,
                'fx': left_intrinsics.fx,
                'fy': left_intrinsics.fy,
                'cx': left_intrinsics.ppx,
                'cy': left_intrinsics.ppy,
                'model': str(left_intrinsics.model),
                'coeffs': list(left_intrinsics.coeffs)
            }
            
            # 获取右红外内参
            right_stream = self._profile.get_stream(rs.stream.infrared, 2)
            right_intrinsics = right_stream.as_video_stream_profile().get_intrinsics()
            
            right_params = {
                'width': right_intrinsics.width,
                'height': right_intrinsics.height,
                'fx': right_intrinsics.fx,
                'fy': right_intrinsics.fy,
                'cx': right_intrinsics.ppx,
                'cy': right_intrinsics.ppy,
                'model': str(right_intrinsics.model),
                'coeffs': list(right_intrinsics.coeffs)
            }
            
            return left_params, right_params
            
        except:
            return None, None
    
    def get_extrinsics(self) -> Optional[Dict]:
        """
        获取左右相机之间的外参（从RealSense出厂标定）
        
        Returns:
            Dict: 包含旋转矩阵R和平移向量T
        """
        if not self._is_opened or self._profile is None:
            return None
        
        try:
            left_stream = self._profile.get_stream(rs.stream.infrared, 1)
            right_stream = self._profile.get_stream(rs.stream.infrared, 2)
            
            extrinsics = left_stream.get_extrinsics_to(right_stream)
            
            return {
                'rotation': np.array(extrinsics.rotation).reshape(3, 3),
                'translation': np.array(extrinsics.translation)
            }
            
        except:
            return None
    
    def set_exposure(self, exposure_us: float) -> bool:
        """设置曝光时间（微秒）"""
        if not self._is_opened or self._profile is None:
            return False
        
        try:
            device = self._profile.get_device()
            depth_sensor = device.first_depth_sensor()
            
            # 关闭自动曝光
            if depth_sensor.supports(rs.option.enable_auto_exposure):
                depth_sensor.set_option(rs.option.enable_auto_exposure, 0)
            
            if depth_sensor.supports(rs.option.exposure):
                depth_sensor.set_option(rs.option.exposure, exposure_us)
                return True
                
        except:
            pass
        
        return False
    
    def set_emitter(self, enabled: bool) -> bool:
        """设置红外发射器开关"""
        if not self._is_opened or self._profile is None:
            return False
        
        try:
            device = self._profile.get_device()
            depth_sensor = device.first_depth_sensor()
            
            if depth_sensor.supports(rs.option.emitter_enabled):
                depth_sensor.set_option(rs.option.emitter_enabled, 1 if enabled else 0)
                self._emitter_enabled = enabled
                return True
                
        except:
            pass
        
        return False
    
    def __enter__(self):
        """上下文管理器入口"""
        self.open()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器退出"""
        self.close()
        return False
