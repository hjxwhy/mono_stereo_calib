"""
控制面板组件
提供标定参数设置和操作按钮
"""

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QComboBox, QSpinBox, QDoubleSpinBox,
    QGroupBox, QRadioButton, QButtonGroup, QFrame,
    QCheckBox, QFileDialog, QMessageBox, QLineEdit
)
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QIntValidator
from enum import Enum

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from calibration import BoardType


class CalibrationMode(Enum):
    """标定模式"""
    MONO = "mono"
    STEREO = "stereo"


class ControlPanel(QWidget):
    """
    控制面板
    
    提供相机选择、标定板配置、操作按钮等控件。
    """
    
    # 信号
    mode_changed = pyqtSignal(CalibrationMode)
    board_config_changed = pyqtSignal(dict)
    capture_requested = pyqtSignal()
    undo_requested = pyqtSignal()
    clear_requested = pyqtSignal()
    auto_capture_toggled = pyqtSignal(bool)  # 自动采集状态变化
    realsense_stereo_toggled = pyqtSignal(bool)  # RealSense双目模式变化
    usb_stereo_toggled = pyqtSignal(bool, int)  # USB拼接双目模式 (enabled, device_index)
    zmq_stereo_toggled = pyqtSignal(bool, str, int)  # ZMQ双目模式 (enabled, address, port)
    calibrate_requested = pyqtSignal()
    save_requested = pyqtSignal()
    verify_requested = pyqtSignal()
    camera_changed = pyqtSignal(int, int)  # (camera_index, side: 0=left/mono, 1=right)
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self._setup_ui()
    
    def _setup_ui(self):
        """初始化UI"""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)
        layout.setSpacing(10)
        
        # 标定模式
        mode_group = self._create_mode_group()
        layout.addWidget(mode_group)
        
        # 相机选择
        camera_group = self._create_camera_group()
        layout.addWidget(camera_group)
        
        # 标定板配置
        board_group = self._create_board_group()
        layout.addWidget(board_group)
        
        # 采集控制
        capture_group = self._create_capture_group()
        layout.addWidget(capture_group)
        
        # 标定控制
        calibrate_group = self._create_calibrate_group()
        layout.addWidget(calibrate_group)
        
        layout.addStretch()
    
    def _create_mode_group(self) -> QGroupBox:
        """创建标定模式组"""
        group = QGroupBox("标定模式")
        group.setStyleSheet(self._get_group_style())
        layout = QHBoxLayout(group)
        
        self._mode_group = QButtonGroup(self)
        
        self._mono_radio = QRadioButton("单目")
        self._mono_radio.setChecked(True)
        self._mono_radio.setStyleSheet("color: #ffffff;")
        self._mode_group.addButton(self._mono_radio, 0)
        layout.addWidget(self._mono_radio)
        
        self._stereo_radio = QRadioButton("双目")
        self._stereo_radio.setStyleSheet("color: #ffffff;")
        self._mode_group.addButton(self._stereo_radio, 1)
        layout.addWidget(self._stereo_radio)
        
        self._mode_group.idToggled.connect(self._on_mode_changed)
        
        return group
    
    def _create_camera_group(self) -> QGroupBox:
        """创建相机选择组"""
        group = QGroupBox("相机")
        group.setStyleSheet(self._get_group_style())
        layout = QVBoxLayout(group)
        
        # 左/单目相机
        left_row = QHBoxLayout()
        self._left_camera_label = QLabel("相机:")
        self._left_camera_label.setStyleSheet("color: #cccccc;")
        self._left_camera_label.setFixedWidth(60)
        left_row.addWidget(self._left_camera_label)
        
        self._left_camera_combo = QComboBox()
        self._left_camera_combo.addItem("USB相机 0", 0)
        self._left_camera_combo.addItem("USB相机 1", 1)
        self._left_camera_combo.addItem("USB相机 2", 2)
        self._left_camera_combo.addItem("RealSense", -1)
        self._left_camera_combo.addItem("ZMQ网络相机", -2)
        self._left_camera_combo.setStyleSheet(self._get_combo_style())
        self._left_camera_combo.currentIndexChanged.connect(self._on_left_camera_changed)
        left_row.addWidget(self._left_camera_combo)
        layout.addLayout(left_row)
        
        # USB拼接双目选项（初始隐藏，双目模式+USB相机时显示）
        self._usb_stereo_check = QCheckBox("拼接式双目相机（左右图像并排）")
        self._usb_stereo_check.setStyleSheet("color: #ffb74d; margin-left: 60px;")
        self._usb_stereo_check.setToolTip("适用于输出左右图像拼接在一起的USB双目相机")
        self._usb_stereo_check.toggled.connect(self._on_usb_stereo_toggled)
        self._usb_stereo_check.hide()  # 初始隐藏，只在双目模式显示
        layout.addWidget(self._usb_stereo_check)
        
        # RealSense双目红外选项（初始隐藏，选择RealSense时显示）
        self._realsense_stereo_check = QCheckBox("使用双目红外模式（左右IR相机）")
        self._realsense_stereo_check.setStyleSheet("color: #4fc3f7; margin-left: 60px;")
        self._realsense_stereo_check.setToolTip("使用RealSense的左右红外相机进行双目标定")
        self._realsense_stereo_check.toggled.connect(self._on_realsense_stereo_toggled)
        self._realsense_stereo_check.hide()  # 初始隐藏
        layout.addWidget(self._realsense_stereo_check)
        
        # ZMQ双目选项（初始隐藏，选择ZMQ时显示）
        self._zmq_stereo_check = QCheckBox("ZMQ双目模式（左右图像拼接）")
        self._zmq_stereo_check.setStyleSheet("color: #81c784; margin-left: 60px;")
        self._zmq_stereo_check.setToolTip("通过ZMQ接收左右拼接的双目图像")
        self._zmq_stereo_check.toggled.connect(self._on_zmq_stereo_toggled)
        self._zmq_stereo_check.hide()
        layout.addWidget(self._zmq_stereo_check)
        
        # ZMQ设置（初始隐藏）
        self._zmq_settings_widget = QWidget()
        zmq_layout = QVBoxLayout(self._zmq_settings_widget)
        zmq_layout.setContentsMargins(60, 0, 0, 0)
        zmq_layout.setSpacing(5)
        
        # 服务器地址
        addr_row = QHBoxLayout()
        addr_label = QLabel("地址:")
        addr_label.setStyleSheet("color: #aaaaaa;")
        addr_label.setFixedWidth(40)
        addr_row.addWidget(addr_label)
        self._zmq_address_edit = QLineEdit("127.0.0.1")
        self._zmq_address_edit.setStyleSheet("""
            QLineEdit {
                background-color: #3c3c3c;
                color: #ffffff;
                border: 1px solid #555555;
                border-radius: 3px;
                padding: 3px 6px;
            }
        """)
        self._zmq_address_edit.setPlaceholderText("服务器IP地址")
        addr_row.addWidget(self._zmq_address_edit)
        zmq_layout.addLayout(addr_row)
        
        # 端口
        port_row = QHBoxLayout()
        port_label = QLabel("端口:")
        port_label.setStyleSheet("color: #aaaaaa;")
        port_label.setFixedWidth(40)
        port_row.addWidget(port_label)
        self._zmq_port_edit = QLineEdit("5555")
        self._zmq_port_edit.setValidator(QIntValidator(1, 65535))
        self._zmq_port_edit.setStyleSheet("""
            QLineEdit {
                background-color: #3c3c3c;
                color: #ffffff;
                border: 1px solid #555555;
                border-radius: 3px;
                padding: 3px 6px;
            }
        """)
        port_row.addWidget(self._zmq_port_edit)
        zmq_layout.addLayout(port_row)
        
        # 连接按钮
        self._zmq_connect_btn = QPushButton("连接")
        self._zmq_connect_btn.setStyleSheet("""
            QPushButton {
                background-color: #81c784;
                color: #000000;
                border: none;
                border-radius: 4px;
                padding: 5px 15px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #a5d6a7;
            }
            QPushButton:pressed {
                background-color: #66bb6a;
            }
        """)
        self._zmq_connect_btn.clicked.connect(self._on_zmq_connect_clicked)
        zmq_layout.addWidget(self._zmq_connect_btn)
        
        self._zmq_settings_widget.hide()
        layout.addWidget(self._zmq_settings_widget)
        
        # 右相机（双目模式）
        right_row = QHBoxLayout()
        self._right_camera_label = QLabel("右相机:")
        self._right_camera_label.setStyleSheet("color: #cccccc;")
        self._right_camera_label.setFixedWidth(60)
        right_row.addWidget(self._right_camera_label)
        
        self._right_camera_combo = QComboBox()
        self._right_camera_combo.addItem("USB相机 0", 0)
        self._right_camera_combo.addItem("USB相机 1", 1)
        self._right_camera_combo.addItem("USB相机 2", 2)
        self._right_camera_combo.addItem("RealSense", -1)
        self._right_camera_combo.setCurrentIndex(1)
        self._right_camera_combo.setStyleSheet(self._get_combo_style())
        self._right_camera_combo.currentIndexChanged.connect(
            lambda idx: self.camera_changed.emit(
                self._right_camera_combo.currentData(), 1
            )
        )
        right_row.addWidget(self._right_camera_combo)
        layout.addLayout(right_row)
        
        # 初始状态下隐藏右相机
        self._right_camera_label.hide()
        self._right_camera_combo.hide()
        
        return group
    
    def _on_left_camera_changed(self, index: int):
        """左相机选择变化"""
        camera_data = self._left_camera_combo.currentData()
        
        # 发送相机变化信号
        self.camera_changed.emit(camera_data, 0)
        
        # 只在双目模式下显示特殊选项
        is_stereo_mode = self._stereo_radio.isChecked()
        
        # 隐藏所有特殊选项
        self._usb_stereo_check.hide()
        self._usb_stereo_check.setChecked(False)
        self._realsense_stereo_check.hide()
        self._realsense_stereo_check.setChecked(False)
        self._zmq_stereo_check.hide()
        self._zmq_stereo_check.setChecked(False)
        self._zmq_settings_widget.hide()
        
        # 根据相机类型显示对应选项
        if camera_data == -1:  # RealSense
            if is_stereo_mode:
                self._realsense_stereo_check.show()
        elif camera_data == -2:  # ZMQ
            self._zmq_settings_widget.show()
            if is_stereo_mode:
                self._zmq_stereo_check.show()
        else:  # USB相机
            if is_stereo_mode:
                self._usb_stereo_check.show()
    
    def _on_usb_stereo_toggled(self, checked: bool):
        """USB拼接双目模式切换"""
        device_index = self._left_camera_combo.currentData()
        if device_index == -1:  # RealSense不支持
            self._usb_stereo_check.setChecked(False)
            return
        
        if checked:
            # 切换到双目模式并隐藏右相机选择
            self._stereo_radio.setChecked(True)
            self._right_camera_label.hide()
            self._right_camera_combo.hide()
        else:
            # 恢复显示右相机选择
            if self._stereo_radio.isChecked():
                self._right_camera_label.show()
                self._right_camera_combo.show()
        
        self.usb_stereo_toggled.emit(checked, device_index)
    
    def is_usb_stereo_mode(self) -> bool:
        """是否使用USB拼接双目模式"""
        return self._usb_stereo_check.isChecked()
    
    def get_usb_stereo_device(self) -> int:
        """获取USB双目设备索引"""
        return self._left_camera_combo.currentData()
    
    def _on_realsense_stereo_toggled(self, checked: bool):
        """RealSense双目模式切换"""
        if checked:
            # 切换到双目模式并隐藏相机选择（使用RealSense双目）
            self._stereo_radio.setChecked(True)
            self._left_camera_label.hide()
            self._left_camera_combo.hide()
            self._right_camera_label.hide()
            self._right_camera_combo.hide()
        else:
            # 恢复显示相机选择
            if self._stereo_radio.isChecked():
                self._left_camera_label.setText("左相机:")
                self._left_camera_label.show()
                self._left_camera_combo.show()
                self._right_camera_label.show()
                self._right_camera_combo.show()
            else:
                self._left_camera_label.setText("相机:")
                self._left_camera_label.show()
                self._left_camera_combo.show()
        
        self.realsense_stereo_toggled.emit(checked)
    
    def is_realsense_stereo_mode(self) -> bool:
        """是否使用RealSense双目模式"""
        return self._realsense_stereo_check.isChecked()
    
    def _on_zmq_stereo_toggled(self, checked: bool):
        """ZMQ双目模式切换"""
        if checked:
            # 切换到双目模式并隐藏右相机选择
            self._stereo_radio.setChecked(True)
            self._right_camera_label.hide()
            self._right_camera_combo.hide()
        else:
            # 恢复显示右相机选择
            if self._stereo_radio.isChecked():
                self._right_camera_label.show()
                self._right_camera_combo.show()
    
    def _on_zmq_connect_clicked(self):
        """ZMQ连接按钮点击"""
        address = self._zmq_address_edit.text().strip()
        port_text = self._zmq_port_edit.text().strip()
        
        if not address:
            QMessageBox.warning(self, "错误", "请输入服务器地址")
            return
        
        try:
            port = int(port_text)
        except ValueError:
            QMessageBox.warning(self, "错误", "端口号无效")
            return
        
        is_stereo = self._zmq_stereo_check.isChecked()
        self.zmq_stereo_toggled.emit(is_stereo, address, port)
    
    def is_zmq_stereo_mode(self) -> bool:
        """是否使用ZMQ双目模式"""
        return self._zmq_stereo_check.isChecked()
    
    def get_zmq_config(self) -> tuple:
        """获取ZMQ配置 (address, port)"""
        address = self._zmq_address_edit.text().strip()
        port = int(self._zmq_port_edit.text().strip() or "5555")
        return address, port
    
    def is_zmq_camera(self) -> bool:
        """当前是否选择了ZMQ相机"""
        return self._left_camera_combo.currentData() == -2
    
    def _create_board_group(self) -> QGroupBox:
        """创建标定板配置组"""
        group = QGroupBox("标定板")
        group.setStyleSheet(self._get_group_style())
        layout = QVBoxLayout(group)
        
        # 标定板类型
        type_row = QHBoxLayout()
        type_label = QLabel("类型:")
        type_label.setStyleSheet("color: #cccccc;")
        type_label.setFixedWidth(60)
        type_row.addWidget(type_label)
        
        self._board_type_combo = QComboBox()
        self._board_type_combo.addItem("棋盘格", BoardType.CHESSBOARD.value)
        self._board_type_combo.addItem("圆形", BoardType.CIRCLES.value)
        self._board_type_combo.addItem("ChArUco", BoardType.CHARUCO.value)
        self._board_type_combo.setStyleSheet(self._get_combo_style())
        self._board_type_combo.currentIndexChanged.connect(self._on_board_config_changed)
        type_row.addWidget(self._board_type_combo)
        layout.addLayout(type_row)
        
        # 尺寸
        size_row = QHBoxLayout()
        size_label = QLabel("尺寸:")
        size_label.setStyleSheet("color: #cccccc;")
        size_label.setFixedWidth(60)
        size_row.addWidget(size_label)
        
        self._cols_spin = QSpinBox()
        self._cols_spin.setRange(3, 20)
        self._cols_spin.setValue(9)
        self._cols_spin.setStyleSheet(self._get_spin_style())
        self._cols_spin.valueChanged.connect(self._on_board_config_changed)
        size_row.addWidget(self._cols_spin)
        
        x_label = QLabel("x")
        x_label.setStyleSheet("color: #888888;")
        size_row.addWidget(x_label)
        
        self._rows_spin = QSpinBox()
        self._rows_spin.setRange(3, 20)
        self._rows_spin.setValue(6)
        self._rows_spin.setStyleSheet(self._get_spin_style())
        self._rows_spin.valueChanged.connect(self._on_board_config_changed)
        size_row.addWidget(self._rows_spin)
        
        layout.addLayout(size_row)
        
        # 格子大小
        square_row = QHBoxLayout()
        square_label = QLabel("格子:")
        square_label.setStyleSheet("color: #cccccc;")
        square_label.setFixedWidth(60)
        square_row.addWidget(square_label)
        
        self._square_size_spin = QDoubleSpinBox()
        self._square_size_spin.setRange(1.0, 1000.0)
        self._square_size_spin.setValue(25.0)
        self._square_size_spin.setSuffix(" mm")
        self._square_size_spin.setStyleSheet(self._get_spin_style())
        self._square_size_spin.valueChanged.connect(self._on_board_config_changed)
        square_row.addWidget(self._square_size_spin)
        
        layout.addLayout(square_row)
        
        return group
    
    def _create_capture_group(self) -> QGroupBox:
        """创建采集控制组"""
        group = QGroupBox("数据采集")
        group.setStyleSheet(self._get_group_style())
        layout = QVBoxLayout(group)
        
        # 按钮行
        btn_row = QHBoxLayout()
        
        self._capture_btn = QPushButton("采集")
        self._capture_btn.setStyleSheet(self._get_button_style("#4CAF50"))
        self._capture_btn.clicked.connect(self.capture_requested.emit)
        btn_row.addWidget(self._capture_btn)
        
        self._undo_btn = QPushButton("撤销")
        self._undo_btn.setStyleSheet(self._get_button_style("#ff9800"))
        self._undo_btn.clicked.connect(self.undo_requested.emit)
        btn_row.addWidget(self._undo_btn)
        
        self._clear_btn = QPushButton("清空")
        self._clear_btn.setStyleSheet(self._get_button_style("#f44336"))
        self._clear_btn.clicked.connect(self._on_clear_clicked)
        btn_row.addWidget(self._clear_btn)
        
        layout.addLayout(btn_row)
        
        # 自动采集选项
        self._auto_capture_check = QCheckBox("自动采集")
        self._auto_capture_check.setStyleSheet("color: #cccccc;")
        self._auto_capture_check.toggled.connect(self.auto_capture_toggled.emit)
        layout.addWidget(self._auto_capture_check)
        
        return group
    
    def _create_calibrate_group(self) -> QGroupBox:
        """创建标定控制组"""
        group = QGroupBox("标定")
        group.setStyleSheet(self._get_group_style())
        layout = QVBoxLayout(group)
        
        # 标定按钮
        self._calibrate_btn = QPushButton("开始标定")
        self._calibrate_btn.setStyleSheet(self._get_button_style("#2196F3", large=True))
        self._calibrate_btn.clicked.connect(self.calibrate_requested.emit)
        layout.addWidget(self._calibrate_btn)
        
        # 结果操作
        result_row = QHBoxLayout()
        
        self._save_btn = QPushButton("保存结果")
        self._save_btn.setStyleSheet(self._get_button_style("#9c27b0"))
        self._save_btn.setEnabled(False)
        self._save_btn.clicked.connect(self.save_requested.emit)
        result_row.addWidget(self._save_btn)
        
        self._verify_btn = QPushButton("验证效果")
        self._verify_btn.setStyleSheet(self._get_button_style("#00bcd4"))
        self._verify_btn.setEnabled(False)
        self._verify_btn.clicked.connect(self.verify_requested.emit)
        result_row.addWidget(self._verify_btn)
        
        layout.addLayout(result_row)
        
        return group
    
    def _on_mode_changed(self, id: int, checked: bool):
        """模式改变处理"""
        if not checked:
            return
        
        camera_data = self._left_camera_combo.currentData()
        
        if id == 0:  # 单目
            mode = CalibrationMode.MONO
            self._left_camera_label.setText("相机:")
            self._right_camera_label.hide()
            self._right_camera_combo.hide()
            # 隐藏双目相关选项
            self._usb_stereo_check.hide()
            self._usb_stereo_check.setChecked(False)
            self._realsense_stereo_check.hide()
            self._realsense_stereo_check.setChecked(False)
            self._zmq_stereo_check.hide()
            self._zmq_stereo_check.setChecked(False)
        else:  # 双目
            mode = CalibrationMode.STEREO
            self._left_camera_label.setText("左相机:")
            self._right_camera_label.show()
            self._right_camera_combo.show()
            # 根据相机类型显示对应的双目选项
            if camera_data == -1:  # RealSense
                self._realsense_stereo_check.show()
                self._usb_stereo_check.hide()
                self._zmq_stereo_check.hide()
            elif camera_data == -2:  # ZMQ
                self._zmq_stereo_check.show()
                self._usb_stereo_check.hide()
                self._realsense_stereo_check.hide()
            else:  # USB相机
                self._usb_stereo_check.show()
                self._realsense_stereo_check.hide()
                self._zmq_stereo_check.hide()
        
        self.mode_changed.emit(mode)
    
    def _on_board_config_changed(self):
        """标定板配置改变处理"""
        config = self.get_board_config()
        self.board_config_changed.emit(config)
    
    def _on_clear_clicked(self):
        """清空按钮点击处理"""
        reply = QMessageBox.question(
            self, "确认清空",
            "确定要清空所有采集的数据吗？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        
        if reply == QMessageBox.StandardButton.Yes:
            self.clear_requested.emit()
    
    def get_mode(self) -> CalibrationMode:
        """获取当前标定模式"""
        if self._mono_radio.isChecked():
            return CalibrationMode.MONO
        return CalibrationMode.STEREO
    
    def get_board_config(self) -> dict:
        """获取标定板配置"""
        return {
            'type': self._board_type_combo.currentData(),
            'cols': self._cols_spin.value(),
            'rows': self._rows_spin.value(),
            'square_size': self._square_size_spin.value()
        }
    
    def is_auto_capture_enabled(self) -> bool:
        """是否启用自动采集"""
        return self._auto_capture_check.isChecked()
    
    def set_calibration_done(self, done: bool):
        """设置标定完成状态"""
        self._save_btn.setEnabled(done)
        self._verify_btn.setEnabled(done)
    
    def set_capture_enabled(self, enabled: bool):
        """设置采集按钮是否可用"""
        self._capture_btn.setEnabled(enabled)
    
    def _get_group_style(self) -> str:
        """获取组框样式"""
        return """
            QGroupBox {
                font-weight: bold;
                font-size: 12px;
                color: #ffffff;
                border: 1px solid #3d3d3d;
                border-radius: 5px;
                margin-top: 10px;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
            }
        """
    
    def _get_combo_style(self) -> str:
        """获取下拉框样式"""
        return """
            QComboBox {
                background-color: #3d3d3d;
                border: 1px solid #555555;
                border-radius: 3px;
                padding: 5px;
                color: #ffffff;
            }
            QComboBox:hover {
                border-color: #4CAF50;
            }
            QComboBox::drop-down {
                border: none;
            }
            QComboBox QAbstractItemView {
                background-color: #3d3d3d;
                color: #ffffff;
                selection-background-color: #4CAF50;
            }
        """
    
    def _get_spin_style(self) -> str:
        """获取数字框样式"""
        return """
            QSpinBox, QDoubleSpinBox {
                background-color: #3d3d3d;
                border: 1px solid #555555;
                border-radius: 3px;
                padding: 5px;
                color: #ffffff;
            }
            QSpinBox:hover, QDoubleSpinBox:hover {
                border-color: #4CAF50;
            }
        """
    
    def _get_button_style(self, color: str, large: bool = False) -> str:
        """获取按钮样式"""
        padding = "10px 20px" if large else "5px 10px"
        font_size = "14px" if large else "12px"
        
        return f"""
            QPushButton {{
                background-color: {color};
                border: none;
                border-radius: 4px;
                padding: {padding};
                color: #ffffff;
                font-weight: bold;
                font-size: {font_size};
            }}
            QPushButton:hover {{
                background-color: {self._lighten_color(color)};
            }}
            QPushButton:pressed {{
                background-color: {self._darken_color(color)};
            }}
            QPushButton:disabled {{
                background-color: #555555;
                color: #888888;
            }}
        """
    
    @staticmethod
    def _lighten_color(hex_color: str) -> str:
        """使颜色变亮"""
        r = int(hex_color[1:3], 16)
        g = int(hex_color[3:5], 16)
        b = int(hex_color[5:7], 16)
        
        r = min(255, r + 30)
        g = min(255, g + 30)
        b = min(255, b + 30)
        
        return f"#{r:02x}{g:02x}{b:02x}"
    
    @staticmethod
    def _darken_color(hex_color: str) -> str:
        """使颜色变暗"""
        r = int(hex_color[1:3], 16)
        g = int(hex_color[3:5], 16)
        b = int(hex_color[5:7], 16)
        
        r = max(0, r - 30)
        g = max(0, g - 30)
        b = max(0, b - 30)
        
        return f"#{r:02x}{g:02x}{b:02x}"
