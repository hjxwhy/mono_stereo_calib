"""
主窗口
整合所有组件的主界面
"""

from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QSplitter, QMenuBar, QMenu, QStatusBar, QMessageBox,
    QFileDialog, QApplication
)
from PyQt6.QtCore import Qt, QTimer, pyqtSlot
from PyQt6.QtGui import QAction, QKeySequence
import numpy as np
import cv2
import time
from typing import Optional, Union

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from cameras import CameraBase, USBCamera
from calibration import (
    BoardDetector, BoardType, DataCollector, StereoDataCollector,
    MonoCalibrator, StereoCalibrator,
    MonoCalibrationResult, StereoCalibrationResult
)
from .camera_view import CameraView
from .progress_panel import ProgressPanel
from .control_panel import ControlPanel, CalibrationMode
from .result_dialog import ResultDialog, VerificationDialog


class MainWindow(QMainWindow):
    """
    主窗口类
    
    整合相机预览、控制面板、进度显示等组件。
    """
    
    def __init__(self):
        super().__init__()
        
        self.setWindowTitle("相机标定工具")
        self.setMinimumSize(1200, 800)
        
        # 状态变量
        self._mode = CalibrationMode.MONO
        self._left_camera: Optional[CameraBase] = None
        self._right_camera: Optional[CameraBase] = None
        self._realsense_stereo = None  # RealSenseStereoCamera实例
        self._realsense_stereo_mode = False  # 是否使用RealSense双目模式
        self._usb_stereo = None  # StereoUSBCamera实例
        self._usb_stereo_mode = False  # 是否使用USB拼接双目模式
        self._zmq_stereo = None  # ZMQStereoCamera实例
        self._zmq_stereo_mode = False  # 是否使用ZMQ双目模式
        
        # 标定相关
        self._board_detector: Optional[BoardDetector] = None
        self._data_collector: Optional[DataCollector] = None
        self._stereo_collector: Optional[StereoDataCollector] = None
        self._mono_calibrator = MonoCalibrator()
        self._stereo_calibrator = StereoCalibrator()
        
        # 结果
        self._mono_result: Optional[MonoCalibrationResult] = None
        self._stereo_result: Optional[StereoCalibrationResult] = None
        
        # 自动采集
        self._auto_capture_timer = QTimer(self)
        self._auto_capture_timer.timeout.connect(self._auto_capture)
        self._last_capture_time = 0
        
        self._setup_ui()
        self._setup_menu()
        self._connect_signals()
        self._apply_dark_theme()
        
        # 初始化标定板检测器
        self._update_board_detector()
    
    def _setup_ui(self):
        """初始化UI"""
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        main_layout = QHBoxLayout(central_widget)
        main_layout.setContentsMargins(5, 5, 5, 5)
        main_layout.setSpacing(5)
        
        # 左侧：相机预览
        preview_splitter = QSplitter(Qt.Orientation.Horizontal)
        
        self._left_view = CameraView("相机")
        preview_splitter.addWidget(self._left_view)
        
        self._right_view = CameraView("右相机")
        self._right_view.hide()
        preview_splitter.addWidget(self._right_view)
        
        # 右侧面板
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        
        # 控制面板
        self._control_panel = ControlPanel()
        right_layout.addWidget(self._control_panel)
        
        # 进度面板
        self._progress_panel = ProgressPanel()
        right_layout.addWidget(self._progress_panel)
        
        # 主分割器
        main_splitter = QSplitter(Qt.Orientation.Horizontal)
        main_splitter.addWidget(preview_splitter)
        main_splitter.addWidget(right_panel)
        main_splitter.setSizes([800, 350])
        
        main_layout.addWidget(main_splitter)
        
        # 状态栏
        self._status_bar = QStatusBar()
        self.setStatusBar(self._status_bar)
        self._status_bar.showMessage("就绪")
    
    def _setup_menu(self):
        """设置菜单栏"""
        menubar = self.menuBar()
        
        # 文件菜单
        file_menu = menubar.addMenu("文件")
        
        load_action = QAction("加载标定结果", self)
        load_action.triggered.connect(self._load_calibration)
        file_menu.addAction(load_action)
        
        save_action = QAction("保存标定结果", self)
        save_action.setShortcut(QKeySequence.StandardKey.Save)
        save_action.triggered.connect(self._save_calibration)
        file_menu.addAction(save_action)
        
        file_menu.addSeparator()
        
        exit_action = QAction("退出", self)
        exit_action.setShortcut(QKeySequence.StandardKey.Quit)
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)
        
        # 相机菜单
        camera_menu = menubar.addMenu("相机")
        
        start_action = QAction("开始预览", self)
        start_action.triggered.connect(self._start_cameras)
        camera_menu.addAction(start_action)
        
        stop_action = QAction("停止预览", self)
        stop_action.triggered.connect(self._stop_cameras)
        camera_menu.addAction(stop_action)
        
        camera_menu.addSeparator()
        
        refresh_action = QAction("刷新相机列表", self)
        refresh_action.triggered.connect(self._refresh_cameras)
        camera_menu.addAction(refresh_action)
        
        # 标定菜单
        calib_menu = menubar.addMenu("标定")
        
        capture_action = QAction("采集帧", self)
        capture_action.setShortcut(Qt.Key.Key_Space)
        capture_action.triggered.connect(self._capture_frame)
        calib_menu.addAction(capture_action)
        
        calibrate_action = QAction("开始标定", self)
        calibrate_action.triggered.connect(self._run_calibration)
        calib_menu.addAction(calibrate_action)
        
        # 帮助菜单
        help_menu = menubar.addMenu("帮助")
        
        about_action = QAction("关于", self)
        about_action.triggered.connect(self._show_about)
        help_menu.addAction(about_action)
    
    def _connect_signals(self):
        """连接信号槽"""
        # 控制面板信号
        self._control_panel.mode_changed.connect(self._on_mode_changed)
        self._control_panel.board_config_changed.connect(self._on_board_config_changed)
        self._control_panel.capture_requested.connect(self._capture_frame)
        self._control_panel.undo_requested.connect(self._undo_capture)
        self._control_panel.clear_requested.connect(self._clear_captures)
        self._control_panel.calibrate_requested.connect(self._run_calibration)
        self._control_panel.save_requested.connect(self._save_calibration)
        self._control_panel.verify_requested.connect(self._verify_calibration)
        self._control_panel.camera_changed.connect(self._on_camera_changed)
        self._control_panel.auto_capture_toggled.connect(self._on_auto_capture_toggled)
        self._control_panel.realsense_stereo_toggled.connect(self._on_realsense_stereo_toggled)
        self._control_panel.usb_stereo_toggled.connect(self._on_usb_stereo_toggled)
        self._control_panel.zmq_stereo_toggled.connect(self._on_zmq_stereo_toggled)
    
    def _apply_dark_theme(self):
        """应用深色主题"""
        self.setStyleSheet("""
            QMainWindow {
                background-color: #1e1e1e;
            }
            QWidget {
                background-color: #1e1e1e;
                color: #ffffff;
            }
            QMenuBar {
                background-color: #2d2d2d;
                color: #ffffff;
                border-bottom: 1px solid #3d3d3d;
            }
            QMenuBar::item:selected {
                background-color: #3d3d3d;
            }
            QMenu {
                background-color: #2d2d2d;
                color: #ffffff;
                border: 1px solid #3d3d3d;
            }
            QMenu::item:selected {
                background-color: #4CAF50;
            }
            QStatusBar {
                background-color: #2d2d2d;
                color: #888888;
            }
            QSplitter::handle {
                background-color: #3d3d3d;
            }
        """)
    
    def _update_board_detector(self):
        """更新标定板检测器"""
        config = self._control_panel.get_board_config()
        
        board_type = BoardType(config['type'])
        pattern_size = (config['cols'], config['rows'])
        square_size = config['square_size']
        
        self._board_detector = BoardDetector(
            board_type=board_type,
            pattern_size=pattern_size,
            square_size=square_size
        )
        
        # 更新数据采集器
        # 使用默认尺寸，实际尺寸会在相机连接后更新
        image_size = (1280, 720)
        
        if self._mode == CalibrationMode.MONO:
            self._data_collector = DataCollector(image_size)
        else:
            self._stereo_collector = StereoDataCollector(image_size)
    
    def _process_frame(self, frame: np.ndarray) -> np.ndarray:
        """处理帧（检测并绘制角点）"""
        if self._board_detector is None:
            return frame
        
        result = self._board_detector.detect(frame)
        
        if result.success:
            frame = self._board_detector.draw_corners(frame, result)
        
        return frame
    
    @pyqtSlot(CalibrationMode)
    def _on_mode_changed(self, mode: CalibrationMode):
        """模式改变处理"""
        self._mode = mode
        
        if mode == CalibrationMode.MONO:
            self._right_view.hide()
            self._left_view.setWindowTitle("相机")
        else:
            self._right_view.show()
            self._left_view.setWindowTitle("左相机")
        
        # 重新初始化数据采集器
        self._update_board_detector()
        self._progress_panel.reset()
    
    @pyqtSlot(dict)
    def _on_board_config_changed(self, config: dict):
        """标定板配置改变处理"""
        self._update_board_detector()
    
    @pyqtSlot(int, int)
    def _on_camera_changed(self, camera_index: int, side: int):
        """相机选择改变处理"""
        if side == 0:  # 左/单目相机
            self._stop_cameras()
            
            if camera_index >= 0:
                # USB相机
                self._left_camera = USBCamera(camera_index)
                self._start_cameras()
            elif camera_index == -1:
                # RealSense
                try:
                    from cameras import RealSenseCamera
                    self._left_camera = RealSenseCamera()
                    self._start_cameras()
                except ImportError:
                    QMessageBox.warning(
                        self, "警告",
                        "RealSense SDK未安装，请安装pyrealsense2"
                    )
                    return
            elif camera_index == -2:
                # ZMQ相机 - 不立即启动，等待用户点击"连接"按钮
                self._status_bar.showMessage("请设置ZMQ服务器地址和端口，然后点击连接")
                return
        
        else:  # 右相机
            if self._right_view.is_running:
                self._right_view.stop()
            
            if camera_index >= 0:
                self._right_camera = USBCamera(camera_index)
            elif camera_index == -1:
                try:
                    from cameras import RealSenseCamera
                    self._right_camera = RealSenseCamera()
                except ImportError:
                    return
            elif camera_index == -2:
                # ZMQ相机作为右相机不支持
                return
            
            if self._mode == CalibrationMode.STEREO:
                self._right_view.set_camera(self._right_camera)
                self._right_view.set_frame_processor(self._process_frame)
                self._right_view.start()
    
    def _start_cameras(self):
        """开始相机预览"""
        if self._left_camera is None:
            # 默认使用USB相机0
            self._left_camera = USBCamera(0)
        
        self._left_view.set_camera(self._left_camera)
        self._left_view.set_frame_processor(self._process_frame)
        self._left_view.start()
        
        if self._mode == CalibrationMode.STEREO:
            if self._right_camera is None:
                self._right_camera = USBCamera(1)
            
            self._right_view.set_camera(self._right_camera)
            self._right_view.set_frame_processor(self._process_frame)
            self._right_view.start()
        
        self._status_bar.showMessage("相机预览已启动")
        
        # 启动自动采集检查（如果已启用）
        if self._control_panel.is_auto_capture_enabled():
            self._auto_capture_timer.start(500)
            self._status_bar.showMessage("相机预览已启动 (自动采集已启用)")
    
    def _stop_cameras(self):
        """停止相机预览"""
        self._left_view.stop()
        self._right_view.stop()
        
        self._auto_capture_timer.stop()
        
        # 停止RealSense双目定时器
        if hasattr(self, '_realsense_stereo_timer') and self._realsense_stereo_timer:
            self._realsense_stereo_timer.stop()
            self._realsense_stereo_timer = None
        
        # 关闭RealSense双目相机
        if self._realsense_stereo:
            self._realsense_stereo.close()
            self._realsense_stereo = None
        
        # 停止USB双目定时器
        if hasattr(self, '_usb_stereo_timer') and self._usb_stereo_timer:
            self._usb_stereo_timer.stop()
            self._usb_stereo_timer = None
        
        # 关闭USB双目相机
        if self._usb_stereo:
            self._usb_stereo.close()
            self._usb_stereo = None
        
        # 停止ZMQ双目定时器
        if hasattr(self, '_zmq_stereo_timer') and self._zmq_stereo_timer:
            self._zmq_stereo_timer.stop()
            self._zmq_stereo_timer = None
        
        # 关闭ZMQ双目相机
        if self._zmq_stereo:
            self._zmq_stereo.close()
            self._zmq_stereo = None
        
        self._status_bar.showMessage("相机预览已停止")
    
    def _refresh_cameras(self):
        """刷新相机列表"""
        available = USBCamera.list_available_cameras()
        self._status_bar.showMessage(f"检测到 {len(available)} 个相机")
    
    def _capture_frame(self):
        """采集当前帧"""
        if self._board_detector is None:
            return
        
        if self._realsense_stereo_mode:
            self._capture_realsense_stereo_frame()
        elif self._usb_stereo_mode:
            self._capture_usb_stereo_frame()
        elif self._zmq_stereo_mode:
            self._capture_zmq_stereo_frame()
        elif self._mode == CalibrationMode.MONO:
            self._capture_mono_frame()
        else:
            self._capture_stereo_frame()
    
    def _capture_mono_frame(self):
        """采集单目帧"""
        frame = self._left_view.get_current_frame()
        if frame is None:
            self._status_bar.showMessage("无法获取图像")
            return
        
        result = self._board_detector.detect(frame)
        
        if not result.success:
            self._status_bar.showMessage("未检测到标定板")
            return
        
        # 更新图像尺寸
        h, w = frame.shape[:2]
        if self._data_collector is None or self._data_collector.image_size != (w, h):
            self._data_collector = DataCollector((w, h))
        
        # 获取物体坐标
        obj_points = self._board_detector.get_object_points_for_result(result)
        
        # 添加样本
        if self._data_collector.add_sample(result, obj_points, time.time()):
            coverage = self._data_collector.get_coverage()
            self._progress_panel.update_coverage(
                coverage, self._data_collector.sample_count
            )
            self._progress_panel.set_suggestion(
                self._data_collector.get_suggestion()
            )
            self._status_bar.showMessage(
                f"已采集 {self._data_collector.sample_count} 帧"
            )
        else:
            self._status_bar.showMessage("采集失败")
    
    def _capture_stereo_frame(self):
        """采集双目帧"""
        left_frame = self._left_view.get_current_frame()
        right_frame = self._right_view.get_current_frame()
        
        if left_frame is None or right_frame is None:
            self._status_bar.showMessage("无法获取图像")
            return
        
        left_result = self._board_detector.detect(left_frame)
        right_result = self._board_detector.detect(right_frame)
        
        if not left_result.success or not right_result.success:
            self._status_bar.showMessage("两个相机都需要检测到标定板")
            return
        
        # 更新图像尺寸
        h, w = left_frame.shape[:2]
        if self._stereo_collector is None or self._stereo_collector.left_collector.image_size != (w, h):
            self._stereo_collector = StereoDataCollector((w, h))
        
        # 获取物体坐标
        left_obj = self._board_detector.get_object_points_for_result(left_result)
        right_obj = self._board_detector.get_object_points_for_result(right_result)
        
        # 添加样本对
        if self._stereo_collector.add_sample_pair(
            left_result, right_result, left_obj, right_obj, time.time()
        ):
            left_coverage, right_coverage = self._stereo_collector.get_coverage()
            # 使用覆盖率较低的那个
            coverage = left_coverage if left_coverage.overall < right_coverage.overall else right_coverage
            self._progress_panel.update_coverage(
                coverage, self._stereo_collector.sample_count
            )
            self._progress_panel.set_suggestion(
                self._stereo_collector.get_suggestion()
            )
            self._status_bar.showMessage(
                f"已采集 {self._stereo_collector.sample_count} 帧"
            )
        else:
            self._status_bar.showMessage("采集失败")
    
    def _on_auto_capture_toggled(self, enabled: bool):
        """自动采集开关变化处理"""
        if enabled:
            # 检查相机是否运行
            if self._realsense_stereo_mode:
                camera_running = self._realsense_stereo is not None
            elif self._usb_stereo_mode:
                camera_running = self._usb_stereo is not None
            elif self._mode == CalibrationMode.STEREO:
                camera_running = self._left_view.is_running and self._right_view.is_running
            else:
                camera_running = self._left_view.is_running
            
            if camera_running:
                self._auto_capture_timer.start(500)
                self._status_bar.showMessage("自动采集已启用")
            else:
                self._status_bar.showMessage("请先启动相机")
        else:
            self._auto_capture_timer.stop()
            self._status_bar.showMessage("自动采集已禁用")
    
    def _on_realsense_stereo_toggled(self, enabled: bool):
        """RealSense双目模式切换处理"""
        self._stop_cameras()
        self._realsense_stereo_mode = enabled
        
        if enabled:
            # 切换到RealSense双目模式
            self._mode = CalibrationMode.STEREO
            self._right_view.show()
            self._start_realsense_stereo()
        else:
            # 关闭RealSense双目
            if self._realsense_stereo:
                self._realsense_stereo.close()
                self._realsense_stereo = None
            self._status_bar.showMessage("RealSense双目模式已关闭")
    
    def _start_realsense_stereo(self):
        """启动RealSense双目模式"""
        try:
            from cameras import RealSenseStereoCamera
            
            self._realsense_stereo = RealSenseStereoCamera(
                emitter_enabled=False  # 标定时关闭红外发射器
            )
            
            if not self._realsense_stereo.open():
                QMessageBox.warning(self, "警告", "无法打开RealSense双目相机")
                return
            
            self._status_bar.showMessage("RealSense双目模式已启动")
            
            # 启动双目预览定时器
            self._realsense_stereo_timer = QTimer(self)
            self._realsense_stereo_timer.timeout.connect(self._update_realsense_stereo_preview)
            self._realsense_stereo_timer.start(33)  # 约30fps
            
            # 更新数据采集器
            width, height = self._realsense_stereo.get_resolution()
            self._stereo_collector = StereoDataCollector((width, height))
            
            # 如果已启用自动采集，启动定时器
            if self._control_panel.is_auto_capture_enabled():
                self._auto_capture_timer.start(500)
                self._status_bar.showMessage("RealSense双目模式已启动 (自动采集已启用)")
            
        except ImportError:
            QMessageBox.warning(
                self, "警告",
                "RealSense SDK未安装，请安装pyrealsense2"
            )
        except Exception as e:
            QMessageBox.warning(self, "错误", f"启动RealSense双目失败: {e}")
    
    def _on_usb_stereo_toggled(self, enabled: bool, device_index: int):
        """USB拼接双目模式切换处理"""
        self._stop_cameras()
        self._usb_stereo_mode = enabled
        
        if enabled:
            # 切换到USB拼接双目模式
            self._mode = CalibrationMode.STEREO
            self._right_view.show()
            self._start_usb_stereo(device_index)
        else:
            # 关闭USB拼接双目
            if self._usb_stereo:
                self._usb_stereo.close()
                self._usb_stereo = None
            self._status_bar.showMessage("USB拼接双目模式已关闭")
    
    def _start_usb_stereo(self, device_index: int):
        """启动USB拼接双目模式"""
        try:
            from cameras import StereoUSBCamera
            
            self._usb_stereo = StereoUSBCamera(
                device=device_index,
                resolution=(1280, 480)
            )
            
            if not self._usb_stereo.open():
                QMessageBox.warning(self, "警告", "无法打开USB拼接双目相机")
                return
            
            self._status_bar.showMessage("USB拼接双目模式已启动")
            
            # 启动双目预览定时器
            self._usb_stereo_timer = QTimer(self)
            self._usb_stereo_timer.timeout.connect(self._update_usb_stereo_preview)
            self._usb_stereo_timer.start(33)  # 约30fps
            
            # 更新数据采集器
            width, height = self._usb_stereo.get_resolution()
            self._stereo_collector = StereoDataCollector((width, height))
            
            # 如果已启用自动采集，启动定时器
            if self._control_panel.is_auto_capture_enabled():
                self._auto_capture_timer.start(500)
                self._status_bar.showMessage("USB拼接双目模式已启动 (自动采集已启用)")
            
        except Exception as e:
            QMessageBox.warning(self, "错误", f"启动USB拼接双目失败: {e}")
    
    def _update_usb_stereo_preview(self):
        """更新USB拼接双目预览"""
        if self._usb_stereo is None:
            return
        
        ret, left_frame, right_frame = self._usb_stereo.read()
        
        if ret and left_frame is not None and right_frame is not None:
            # 检测并绘制角点
            left_display = self._process_frame(left_frame.copy())
            right_display = self._process_frame(right_frame.copy())
            
            # 更新预览
            self._left_view.display_image(left_display)
            self._right_view.display_image(right_display)
            
            # 更新状态
            self._left_view.set_status("USB双目 左", False)
            self._right_view.set_status("USB双目 右", False)
    
    def _capture_usb_stereo_frame(self):
        """采集USB拼接双目帧"""
        if self._usb_stereo is None:
            self._status_bar.showMessage("USB拼接双目未启动")
            return
        
        ret, left_frame, right_frame = self._usb_stereo.read()
        
        if not ret or left_frame is None or right_frame is None:
            self._status_bar.showMessage("无法获取图像")
            return
        
        left_result = self._board_detector.detect(left_frame)
        right_result = self._board_detector.detect(right_frame)
        
        if not left_result.success or not right_result.success:
            self._status_bar.showMessage("两个相机都需要检测到标定板")
            return
        
        # 更新图像尺寸
        h, w = left_frame.shape[:2]
        if self._stereo_collector is None or self._stereo_collector.left_collector.image_size != (w, h):
            self._stereo_collector = StereoDataCollector((w, h))
        
        # 获取物体坐标
        left_obj = self._board_detector.get_object_points_for_result(left_result)
        right_obj = self._board_detector.get_object_points_for_result(right_result)
        
        # 添加样本对
        if self._stereo_collector.add_sample_pair(
            left_result, right_result, left_obj, right_obj, time.time()
        ):
            left_coverage, right_coverage = self._stereo_collector.get_coverage()
            coverage = left_coverage if left_coverage.overall < right_coverage.overall else right_coverage
            self._progress_panel.update_coverage(
                coverage, self._stereo_collector.sample_count
            )
            self._progress_panel.set_suggestion(
                self._stereo_collector.get_suggestion()
            )
            self._status_bar.showMessage(
                f"已采集 {self._stereo_collector.sample_count} 帧"
            )
        else:
            self._status_bar.showMessage("采集失败")
    
    def _update_realsense_stereo_preview(self):
        """更新RealSense双目预览"""
        if self._realsense_stereo is None:
            return
        
        ret, left_frame, right_frame = self._realsense_stereo.read()
        
        if ret and left_frame is not None and right_frame is not None:
            # 检测并绘制角点
            left_display = self._process_frame(left_frame.copy())
            right_display = self._process_frame(right_frame.copy())
            
            # 更新预览
            self._left_view.display_image(left_display)
            self._right_view.display_image(right_display)
            
            # 更新状态
            self._left_view.set_status("RealSense 左红外", False)
            self._right_view.set_status("RealSense 右红外", False)
    
    def _capture_realsense_stereo_frame(self):
        """采集RealSense双目帧"""
        if self._realsense_stereo is None:
            self._status_bar.showMessage("RealSense双目未启动")
            return
        
        ret, left_frame, right_frame = self._realsense_stereo.read()
        
        if not ret or left_frame is None or right_frame is None:
            self._status_bar.showMessage("无法获取图像")
            return
        
        left_result = self._board_detector.detect(left_frame)
        right_result = self._board_detector.detect(right_frame)
        
        if not left_result.success or not right_result.success:
            self._status_bar.showMessage("两个相机都需要检测到标定板")
            return
        
        # 更新图像尺寸
        h, w = left_frame.shape[:2]
        if self._stereo_collector is None or self._stereo_collector.left_collector.image_size != (w, h):
            self._stereo_collector = StereoDataCollector((w, h))
        
        # 获取物体坐标
        left_obj = self._board_detector.get_object_points_for_result(left_result)
        right_obj = self._board_detector.get_object_points_for_result(right_result)
        
        # 添加样本对
        if self._stereo_collector.add_sample_pair(
            left_result, right_result, left_obj, right_obj, time.time()
        ):
            left_coverage, right_coverage = self._stereo_collector.get_coverage()
            coverage = left_coverage if left_coverage.overall < right_coverage.overall else right_coverage
            self._progress_panel.update_coverage(
                coverage, self._stereo_collector.sample_count
            )
            self._progress_panel.set_suggestion(
                self._stereo_collector.get_suggestion()
            )
            self._status_bar.showMessage(
                f"已采集 {self._stereo_collector.sample_count} 帧"
            )
        else:
            self._status_bar.showMessage("采集失败")
    
    def _on_zmq_stereo_toggled(self, is_stereo: bool, address: str, port: int):
        """ZMQ双目模式切换处理"""
        self._stop_cameras()
        self._zmq_stereo_mode = is_stereo
        
        if is_stereo:
            # 切换到ZMQ双目模式
            self._mode = CalibrationMode.STEREO
            self._right_view.show()
            self._start_zmq_stereo(address, port)
        else:
            # 启动ZMQ单目模式
            self._start_zmq_mono(address, port)
    
    def _start_zmq_stereo(self, address: str, port: int):
        """启动ZMQ双目模式"""
        try:
            from cameras import ZMQStereoCamera
            
            self._zmq_stereo = ZMQStereoCamera(
                server_address=address,
                port=port
            )
            
            if not self._zmq_stereo.open():
                QMessageBox.warning(self, "警告", f"无法连接ZMQ服务器 {address}:{port}")
                return
            
            self._status_bar.showMessage(f"ZMQ双目模式已连接: {address}:{port}")
            
            # 启动双目预览定时器
            self._zmq_stereo_timer = QTimer(self)
            self._zmq_stereo_timer.timeout.connect(self._update_zmq_stereo_preview)
            self._zmq_stereo_timer.start(33)  # 约30fps
            
            # 更新数据采集器
            resolution = self._zmq_stereo.get_resolution()
            if resolution:
                self._stereo_collector = StereoDataCollector(resolution)
            
            # 如果已启用自动采集，启动定时器
            if self._control_panel.is_auto_capture_enabled():
                self._auto_capture_timer.start(500)
                self._status_bar.showMessage(f"ZMQ双目模式已连接 (自动采集已启用)")
            
        except ImportError:
            QMessageBox.warning(self, "错误", "ZMQ库未安装，请安装pyzmq")
        except Exception as e:
            QMessageBox.warning(self, "错误", f"启动ZMQ双目失败: {e}")
    
    def _start_zmq_mono(self, address: str, port: int):
        """启动ZMQ单目模式"""
        try:
            from cameras import ZMQMonoCamera
            
            self._left_camera = ZMQMonoCamera(
                server_address=address,
                port=port
            )
            
            self._start_cameras()
            self._status_bar.showMessage(f"ZMQ单目模式已连接: {address}:{port}")
            
        except ImportError:
            QMessageBox.warning(self, "错误", "ZMQ库未安装，请安装pyzmq")
        except Exception as e:
            QMessageBox.warning(self, "错误", f"启动ZMQ单目失败: {e}")
    
    def _update_zmq_stereo_preview(self):
        """更新ZMQ双目预览"""
        if self._zmq_stereo is None:
            return
        
        ret, left_frame, right_frame = self._zmq_stereo.read()
        
        if ret and left_frame is not None and right_frame is not None:
            # 检测并绘制角点
            left_display = self._process_frame(left_frame.copy())
            right_display = self._process_frame(right_frame.copy())
            
            # 更新预览
            self._left_view.display_image(left_display)
            self._right_view.display_image(right_display)
            
            # 更新状态
            self._left_view.set_status("ZMQ 左", False)
            self._right_view.set_status("ZMQ 右", False)
    
    def _capture_zmq_stereo_frame(self):
        """采集ZMQ双目帧"""
        if self._zmq_stereo is None:
            self._status_bar.showMessage("ZMQ双目未连接")
            return
        
        ret, left_frame, right_frame = self._zmq_stereo.read()
        
        if not ret or left_frame is None or right_frame is None:
            self._status_bar.showMessage("无法获取图像")
            return
        
        left_result = self._board_detector.detect(left_frame)
        right_result = self._board_detector.detect(right_frame)
        
        if not left_result.success or not right_result.success:
            self._status_bar.showMessage("两个相机都需要检测到标定板")
            return
        
        # 更新图像尺寸
        h, w = left_frame.shape[:2]
        if self._stereo_collector is None or self._stereo_collector.left_collector.image_size != (w, h):
            self._stereo_collector = StereoDataCollector((w, h))
        
        # 获取物体坐标
        left_obj = self._board_detector.get_object_points_for_result(left_result)
        right_obj = self._board_detector.get_object_points_for_result(right_result)
        
        # 添加样本对
        if self._stereo_collector.add_sample_pair(
            left_result, right_result, left_obj, right_obj, time.time()
        ):
            left_coverage, right_coverage = self._stereo_collector.get_coverage()
            coverage = left_coverage if left_coverage.overall < right_coverage.overall else right_coverage
            self._progress_panel.update_coverage(
                coverage, self._stereo_collector.sample_count
            )
            self._progress_panel.set_suggestion(
                self._stereo_collector.get_suggestion()
            )
            self._status_bar.showMessage(
                f"已采集 {self._stereo_collector.sample_count} 帧"
            )
        else:
            self._status_bar.showMessage("采集失败")
    
    def _auto_capture(self):
        """自动采集（定时器回调）"""
        if not self._control_panel.is_auto_capture_enabled():
            self._auto_capture_timer.stop()
            return
        
        # 确保相机在运行
        if self._realsense_stereo_mode:
            if self._realsense_stereo is None:
                return
        elif self._usb_stereo_mode:
            if self._usb_stereo is None:
                return
        elif self._zmq_stereo_mode:
            if self._zmq_stereo is None:
                return
        elif self._mode == CalibrationMode.STEREO:
            if not self._left_view.is_running or not self._right_view.is_running:
                return
        elif not self._left_view.is_running:
            return
        
        current_time = time.time()
        if current_time - self._last_capture_time < 1.0:  # 至少1秒间隔
            return
        
        # 检查是否检测到标定板
        if self._realsense_stereo_mode:
            # RealSense双目模式：检查两个相机
            ret, left_frame, right_frame = self._realsense_stereo.read()
            if not ret or left_frame is None or right_frame is None:
                return
            left_result = self._board_detector.detect(left_frame)
            right_result = self._board_detector.detect(right_frame)
            if left_result.success and right_result.success:
                self._capture_frame()
                self._last_capture_time = current_time
            return
        
        if self._usb_stereo_mode:
            # USB拼接双目模式：检查两个相机
            ret, left_frame, right_frame = self._usb_stereo.read()
            if not ret or left_frame is None or right_frame is None:
                return
            left_result = self._board_detector.detect(left_frame)
            right_result = self._board_detector.detect(right_frame)
            if left_result.success and right_result.success:
                self._capture_frame()
                self._last_capture_time = current_time
            return
        
        if self._zmq_stereo_mode:
            # ZMQ双目模式：检查两个相机
            ret, left_frame, right_frame = self._zmq_stereo.read()
            if not ret or left_frame is None or right_frame is None:
                return
            left_result = self._board_detector.detect(left_frame)
            right_result = self._board_detector.detect(right_frame)
            if left_result.success and right_result.success:
                self._capture_frame()
                self._last_capture_time = current_time
            return
        
        # 普通模式
        if self._mode == CalibrationMode.STEREO:
            # 普通双目模式：检查两个相机
            left_frame = self._left_view.get_current_frame()
            right_frame = self._right_view.get_current_frame()
            if left_frame is None or right_frame is None:
                return
            left_result = self._board_detector.detect(left_frame)
            right_result = self._board_detector.detect(right_frame)
            if left_result.success and right_result.success:
                self._capture_frame()
                self._last_capture_time = current_time
        else:
            # 单目模式
            frame = self._left_view.get_current_frame()
            if frame is None:
                return
            result = self._board_detector.detect(frame)
            if result.success:
                self._capture_frame()
                self._last_capture_time = current_time
    
    def _undo_capture(self):
        """撤销上次采集"""
        if self._mode == CalibrationMode.MONO:
            if self._data_collector and self._data_collector.undo_last():
                coverage = self._data_collector.get_coverage()
                self._progress_panel.update_coverage(
                    coverage, self._data_collector.sample_count
                )
                self._status_bar.showMessage("已撤销")
        else:
            if self._stereo_collector and self._stereo_collector.undo_last():
                left_coverage, _ = self._stereo_collector.get_coverage()
                self._progress_panel.update_coverage(
                    left_coverage, self._stereo_collector.sample_count
                )
                self._status_bar.showMessage("已撤销")
    
    def _clear_captures(self):
        """清空所有采集"""
        if self._mode == CalibrationMode.MONO:
            if self._data_collector:
                self._data_collector.clear()
        else:
            if self._stereo_collector:
                self._stereo_collector.clear()
        
        self._progress_panel.reset()
        self._status_bar.showMessage("已清空所有采集数据")
    
    def _run_calibration(self):
        """执行标定"""
        self._status_bar.showMessage("正在标定...")
        QApplication.processEvents()
        
        try:
            if self._mode == CalibrationMode.MONO:
                self._run_mono_calibration()
            else:
                self._run_stereo_calibration()
        except Exception as e:
            QMessageBox.critical(self, "标定失败", f"标定过程出错: {e}")
            self._status_bar.showMessage("标定失败")
    
    def _run_mono_calibration(self):
        """执行单目标定"""
        if self._data_collector is None or self._data_collector.sample_count < 5:
            QMessageBox.warning(self, "警告", "采集的数据不足，请至少采集5帧")
            return
        
        obj_points, img_points = self._data_collector.get_calibration_data()
        image_size = self._data_collector.image_size
        
        result = self._mono_calibrator.calibrate(
            obj_points, img_points, image_size
        )
        
        if result.success:
            self._mono_result = result
            self._control_panel.set_calibration_done(True)
            self._status_bar.showMessage(f"标定完成，RMS误差: {result.rms_error:.4f}")
            
            # 显示结果对话框
            dialog = ResultDialog(result, self)
            dialog.exec()
        else:
            QMessageBox.critical(self, "标定失败", "标定计算失败")
            self._status_bar.showMessage("标定失败")
    
    def _run_stereo_calibration(self):
        """执行双目标定"""
        if self._stereo_collector is None or self._stereo_collector.sample_count < 5:
            QMessageBox.warning(self, "警告", "采集的数据不足，请至少采集5帧")
            return
        
        obj_points, left_points, right_points = self._stereo_collector.get_calibration_data()
        image_size = self._stereo_collector.left_collector.image_size
        
        result = self._stereo_calibrator.calibrate(
            obj_points, left_points, right_points, image_size
        )
        
        if result.success:
            self._stereo_result = result
            self._control_panel.set_calibration_done(True)
            self._status_bar.showMessage(
                f"标定完成，RMS误差: {result.rms_error:.4f}，基线: {result.baseline:.2f}mm"
            )
            
            # 显示结果对话框
            dialog = ResultDialog(result, self)
            dialog.exec()
        else:
            QMessageBox.critical(self, "标定失败", "双目标定计算失败")
            self._status_bar.showMessage("标定失败")
    
    def _save_calibration(self):
        """保存标定结果"""
        result = self._mono_result if self._mode == CalibrationMode.MONO else self._stereo_result
        
        if result is None:
            QMessageBox.warning(self, "警告", "没有可保存的标定结果")
            return
        
        file_filter = "YAML文件 (*.yaml);;JSON文件 (*.json)"
        filepath, _ = QFileDialog.getSaveFileName(
            self, "保存标定结果", "calibration.yaml", file_filter
        )
        
        if filepath:
            try:
                result.save(filepath)
                self._status_bar.showMessage(f"已保存到 {filepath}")
            except Exception as e:
                QMessageBox.critical(self, "保存失败", f"保存失败: {e}")
    
    def _load_calibration(self):
        """加载标定结果"""
        file_filter = "标定文件 (*.yaml *.yml *.json)"
        filepath, _ = QFileDialog.getOpenFileName(
            self, "加载标定结果", "", file_filter
        )
        
        if filepath:
            try:
                # 尝试作为双目结果加载
                try:
                    result = StereoCalibrationResult.load(filepath)
                    self._stereo_result = result
                    self._mode = CalibrationMode.STEREO
                except:
                    result = MonoCalibrationResult.load(filepath)
                    self._mono_result = result
                    self._mode = CalibrationMode.MONO
                
                self._control_panel.set_calibration_done(True)
                self._status_bar.showMessage(f"已加载 {filepath}")
                
                # 显示结果
                dialog = ResultDialog(result, self)
                dialog.exec()
                
            except Exception as e:
                QMessageBox.critical(self, "加载失败", f"加载失败: {e}")
    
    def _verify_calibration(self):
        """验证标定效果"""
        if self._mode == CalibrationMode.MONO and not self._realsense_stereo_mode:
            if self._mono_result is None:
                return
            
            frame = self._left_view.get_current_frame()
            if frame is None:
                QMessageBox.warning(self, "警告", "请先启动相机")
                return
            
            # 去畸变
            undistorted = self._mono_calibrator.undistort_image(frame, self._mono_result)
            
            dialog = VerificationDialog(frame, None, undistorted, None, self)
            dialog.exec()
        
        else:
            if self._stereo_result is None:
                return
            
            # 获取图像
            if self._realsense_stereo_mode and self._realsense_stereo:
                ret, left_frame, right_frame = self._realsense_stereo.read()
                if not ret or left_frame is None or right_frame is None:
                    QMessageBox.warning(self, "警告", "无法获取RealSense图像")
                    return
            else:
                left_frame = self._left_view.get_current_frame()
                right_frame = self._right_view.get_current_frame()
            
            if left_frame is None or right_frame is None:
                QMessageBox.warning(self, "警告", "请先启动相机")
                return
            
            # 获取校正映射
            maps = self._stereo_calibrator.get_rectification_maps(self._stereo_result)
            
            # 校正图像
            rect_left, rect_right = self._stereo_calibrator.rectify_images(
                left_frame, right_frame, self._stereo_result, maps
            )
            
            dialog = VerificationDialog(
                left_frame, right_frame, rect_left, rect_right, self
            )
            dialog.exec()
    
    def _show_about(self):
        """显示关于对话框"""
        QMessageBox.about(
            self, "关于",
            "相机标定工具 v1.0\n\n"
            "支持单目和双目相机的内外参标定。\n\n"
            "功能特点:\n"
            "• 支持棋盘格、圆形、ChArUco标定板\n"
            "• ROS风格的数据采集引导\n"
            "• 实时覆盖率显示\n"
            "• 支持USB摄像头和RealSense相机"
        )
    
    def closeEvent(self, event):
        """关闭事件"""
        self._stop_cameras()
        
        if self._left_camera:
            self._left_camera.close()
        if self._right_camera:
            self._right_camera.close()
        
        event.accept()
