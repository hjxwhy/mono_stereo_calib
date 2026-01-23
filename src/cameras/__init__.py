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

# 尝试导入ZMQ相机
try:
    from .zmq_camera import ZMQStereoCamera, ZMQMonoCamera
    __all__.extend(['ZMQStereoCamera', 'ZMQMonoCamera'])
except ImportError:
    pass
