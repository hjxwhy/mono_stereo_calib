# 相机抽象层
from .camera_base import CameraBase, CameraState, CameraInfo, CameraError, CameraOpenError, CameraReadError
from .usb_camera import USBCamera
from .stereo_usb_camera import StereoUSBCamera

__all__ = [
    'CameraBase', 'CameraState', 'CameraInfo', 
    'CameraError', 'CameraOpenError', 'CameraReadError',
    'USBCamera',
    'StereoUSBCamera'
]

# 尝试导入RealSense相机
try:
    from .realsense_camera import RealSenseCamera, RealSenseStereoCamera
    __all__.extend(['RealSenseCamera', 'RealSenseStereoCamera'])
except ImportError:
    pass
