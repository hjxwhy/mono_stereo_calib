"""
相机预览组件
显示实时相机画面和检测结果
"""

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QLabel, QSizePolicy
)
from PyQt6.QtCore import Qt, QTimer, pyqtSignal, QThread, QMutex
from PyQt6.QtGui import QImage, QPixmap, QPainter, QColor, QFont
import numpy as np
import cv2
from typing import Optional, Callable

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from cameras import CameraBase


class CameraThread(QThread):
    """相机读取线程"""
    frame_ready = pyqtSignal(np.ndarray, np.ndarray)  # (raw_frame, display_frame)
    error_occurred = pyqtSignal(str)
    
    def __init__(self, camera: CameraBase, parent=None):
        super().__init__(parent)
        self._camera = camera
        self._running = False
        self._mutex = QMutex()
        self._frame_processor: Optional[Callable] = None
    
    def set_frame_processor(self, processor: Callable):
        """设置帧处理函数"""
        self._frame_processor = processor
    
    def run(self):
        """线程主循环"""
        self._running = True
        
        while self._running:
            try:
                ret, frame = self._camera.read()
                
                if ret and frame is not None:
                    raw_frame = frame.copy()  # 保存原始帧
                    display_frame = frame
                    
                    # 如果有帧处理函数，调用它（仅用于显示）
                    if self._frame_processor:
                        display_frame = self._frame_processor(frame)
                    
                    self.frame_ready.emit(raw_frame, display_frame)
                else:
                    # 短暂等待后重试
                    self.msleep(10)
                    
            except Exception as e:
                self.error_occurred.emit(str(e))
                self.msleep(100)
        
    def stop(self):
        """停止线程"""
        self._running = False
        self.wait()


class CameraView(QWidget):
    """
    相机预览视图
    
    显示相机画面，支持叠加检测结果。
    """
    
    # 信号
    frame_captured = pyqtSignal(np.ndarray)  # 当用户捕获帧时发出
    
    def __init__(self, title: str = "相机", parent=None):
        super().__init__(parent)
        
        self._title = title
        self._camera: Optional[CameraBase] = None
        self._camera_thread: Optional[CameraThread] = None
        self._current_frame: Optional[np.ndarray] = None
        self._overlay_text: str = ""
        self._show_crosshair: bool = False
        self._frame_processor: Optional[Callable] = None
        
        self._setup_ui()
    
    def _setup_ui(self):
        """初始化UI"""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        
        # 标题标签
        self._title_label = QLabel(self._title)
        self._title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._title_label.setStyleSheet("""
            QLabel {
                background-color: #2d2d2d;
                color: #ffffff;
                padding: 5px;
                font-weight: bold;
                font-size: 12px;
            }
        """)
        layout.addWidget(self._title_label)
        
        # 图像显示标签
        self._image_label = QLabel()
        self._image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._image_label.setMinimumSize(320, 240)
        self._image_label.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding
        )
        self._image_label.setStyleSheet("""
            QLabel {
                background-color: #1a1a1a;
                border: 1px solid #3d3d3d;
            }
        """)
        layout.addWidget(self._image_label)
        
        # 状态标签
        self._status_label = QLabel("未连接")
        self._status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._status_label.setStyleSheet("""
            QLabel {
                background-color: #2d2d2d;
                color: #888888;
                padding: 3px;
                font-size: 11px;
            }
        """)
        layout.addWidget(self._status_label)
        
        # 显示"无信号"图像
        self._show_no_signal()
    
    def _show_no_signal(self):
        """显示无信号状态"""
        placeholder = np.zeros((240, 320, 3), dtype=np.uint8)
        placeholder[:] = (30, 30, 30)
        
        # 绘制文字
        text = "No Signal"
        font = cv2.FONT_HERSHEY_SIMPLEX
        text_size = cv2.getTextSize(text, font, 1, 2)[0]
        text_x = (320 - text_size[0]) // 2
        text_y = (240 + text_size[1]) // 2
        cv2.putText(placeholder, text, (text_x, text_y), font, 1, (80, 80, 80), 2)
        
        self._display_frame(placeholder)
    
    def set_camera(self, camera: CameraBase):
        """设置相机"""
        self.stop()
        self._camera = camera
    
    def set_frame_processor(self, processor: Callable[[np.ndarray], np.ndarray]):
        """
        设置帧处理函数
        
        处理函数接收原始帧，返回处理后的帧用于显示。
        可用于叠加检测结果等。
        """
        self._frame_processor = processor
        if self._camera_thread:
            self._camera_thread.set_frame_processor(processor)
    
    def start(self):
        """开始预览"""
        if self._camera is None:
            return
        
        if not self._camera.is_opened:
            if not self._camera.open():
                self._status_label.setText("相机打开失败")
                return
        
        # 创建并启动相机线程
        self._camera_thread = CameraThread(self._camera, self)
        self._camera_thread.frame_ready.connect(self._on_frame_ready)
        self._camera_thread.error_occurred.connect(self._on_error)
        
        if self._frame_processor:
            self._camera_thread.set_frame_processor(self._frame_processor)
        
        self._camera_thread.start()
        self._status_label.setText("预览中...")
        self._status_label.setStyleSheet("""
            QLabel {
                background-color: #2d2d2d;
                color: #4CAF50;
                padding: 3px;
                font-size: 11px;
            }
        """)
    
    def stop(self):
        """停止预览"""
        if self._camera_thread:
            self._camera_thread.stop()
            self._camera_thread = None
        
        self._status_label.setText("已停止")
        self._status_label.setStyleSheet("""
            QLabel {
                background-color: #2d2d2d;
                color: #888888;
                padding: 3px;
                font-size: 11px;
            }
        """)
    
    def _on_frame_ready(self, raw_frame: np.ndarray, display_frame: np.ndarray):
        """处理新帧"""
        self._current_frame = raw_frame.copy()  # 存储原始帧用于采集
        self._display_frame(display_frame)  # 显示带角点的帧
    
    def _on_error(self, error: str):
        """处理错误"""
        self._status_label.setText(f"错误: {error}")
        self._status_label.setStyleSheet("""
            QLabel {
                background-color: #2d2d2d;
                color: #f44336;
                padding: 3px;
                font-size: 11px;
            }
        """)
    
    def _display_frame(self, frame: np.ndarray):
        """显示帧"""
        if frame is None:
            return
        
        # 添加叠加文字
        if self._overlay_text:
            frame = frame.copy()
            cv2.putText(
                frame, self._overlay_text,
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 255, 0), 2
            )
        
        # 添加十字线
        if self._show_crosshair:
            frame = frame.copy()
            h, w = frame.shape[:2]
            cv2.line(frame, (w//2, 0), (w//2, h), (0, 255, 255), 1)
            cv2.line(frame, (0, h//2), (w, h//2), (0, 255, 255), 1)
        
        # 转换为QImage
        h, w = frame.shape[:2]
        if len(frame.shape) == 3:
            # BGR转RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            bytes_per_line = 3 * w
            q_img = QImage(
                rgb_frame.data, w, h,
                bytes_per_line, QImage.Format.Format_RGB888
            )
        else:
            # 灰度图
            bytes_per_line = w
            q_img = QImage(
                frame.data, w, h,
                bytes_per_line, QImage.Format.Format_Grayscale8
            )
        
        # 缩放到标签大小
        pixmap = QPixmap.fromImage(q_img)
        scaled_pixmap = pixmap.scaled(
            self._image_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )
        
        self._image_label.setPixmap(scaled_pixmap)
    
    def capture_frame(self) -> Optional[np.ndarray]:
        """捕获当前帧"""
        if self._current_frame is not None:
            frame = self._current_frame.copy()
            self.frame_captured.emit(frame)
            return frame
        return None
    
    def get_current_frame(self) -> Optional[np.ndarray]:
        """获取当前帧（不触发信号）"""
        if self._current_frame is not None:
            return self._current_frame.copy()
        return None
    
    def set_overlay_text(self, text: str):
        """设置叠加文字"""
        self._overlay_text = text
    
    def set_crosshair(self, show: bool):
        """设置是否显示十字线"""
        self._show_crosshair = show
    
    def set_status(self, status: str, is_error: bool = False):
        """设置状态文字"""
        self._status_label.setText(status)
        if is_error:
            self._status_label.setStyleSheet("""
                QLabel {
                    background-color: #2d2d2d;
                    color: #f44336;
                    padding: 3px;
                    font-size: 11px;
                }
            """)
        else:
            self._status_label.setStyleSheet("""
                QLabel {
                    background-color: #2d2d2d;
                    color: #4CAF50;
                    padding: 3px;
                    font-size: 11px;
                }
            """)
    
    def display_image(self, image: np.ndarray):
        """直接显示图像（不通过相机）"""
        self._current_frame = image.copy()
        self._display_frame(image)
    
    @property
    def is_running(self) -> bool:
        """是否正在预览"""
        return self._camera_thread is not None and self._camera_thread.isRunning()
    
    def closeEvent(self, event):
        """关闭事件"""
        self.stop()
        super().closeEvent(event)
