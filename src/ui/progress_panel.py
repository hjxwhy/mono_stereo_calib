"""
进度面板组件
显示ROS风格的X/Y/Size/Skew覆盖率进度条
"""

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QProgressBar, QGroupBox, QFrame
)
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor, QPalette

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from calibration import CoverageMetrics


class ColoredProgressBar(QProgressBar):
    """带颜色渐变的进度条"""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setTextVisible(True)
        self.setFormat("%p%")
        self._update_style(0)
    
    def setValue(self, value: int):
        """设置值并更新颜色"""
        super().setValue(value)
        self._update_style(value)
    
    def _update_style(self, value: int):
        """根据值更新样式"""
        if value < 30:
            color = "#f44336"  # 红色
        elif value < 60:
            color = "#ff9800"  # 橙色
        elif value < 80:
            color = "#ffeb3b"  # 黄色
        else:
            color = "#4CAF50"  # 绿色
        
        self.setStyleSheet(f"""
            QProgressBar {{
                border: 1px solid #3d3d3d;
                border-radius: 3px;
                background-color: #2d2d2d;
                text-align: center;
                color: white;
                font-size: 11px;
            }}
            QProgressBar::chunk {{
                background-color: {color};
                border-radius: 2px;
            }}
        """)


class ProgressPanel(QWidget):
    """
    进度面板
    
    显示数据采集的覆盖率进度，包括X、Y、Size、Skew四个维度。
    """
    
    # 信号
    ready_for_calibration = pyqtSignal()  # 当数据充足时发出
    
    def __init__(self, parent=None):
        super().__init__(parent)
        
        self._thresholds = {
            'x': 60,
            'y': 60,
            'size': 40,
            'skew': 30
        }
        
        self._setup_ui()
    
    def _setup_ui(self):
        """初始化UI"""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)
        layout.setSpacing(8)
        
        # 标题
        title_label = QLabel("标定进度")
        title_label.setStyleSheet("""
            QLabel {
                font-weight: bold;
                font-size: 13px;
                color: #ffffff;
                padding: 5px;
            }
        """)
        layout.addWidget(title_label)
        
        # 进度条容器
        progress_frame = QFrame()
        progress_frame.setStyleSheet("""
            QFrame {
                background-color: #252525;
                border: 1px solid #3d3d3d;
                border-radius: 5px;
            }
        """)
        progress_layout = QVBoxLayout(progress_frame)
        progress_layout.setContentsMargins(10, 10, 10, 10)
        progress_layout.setSpacing(8)
        
        # X覆盖率
        x_row = self._create_progress_row("X (左右)", "水平方向覆盖")
        self._x_bar = x_row[1]
        progress_layout.addLayout(x_row[0])
        
        # Y覆盖率
        y_row = self._create_progress_row("Y (上下)", "垂直方向覆盖")
        self._y_bar = y_row[1]
        progress_layout.addLayout(y_row[0])
        
        # Size覆盖率
        size_row = self._create_progress_row("Size (远近)", "距离变化覆盖")
        self._size_bar = size_row[1]
        progress_layout.addLayout(size_row[0])
        
        # Skew覆盖率
        skew_row = self._create_progress_row("Skew (倾斜)", "倾斜角度覆盖")
        self._skew_bar = skew_row[1]
        progress_layout.addLayout(skew_row[0])
        
        layout.addWidget(progress_frame)
        
        # 采集信息
        info_frame = QFrame()
        info_frame.setStyleSheet("""
            QFrame {
                background-color: #252525;
                border: 1px solid #3d3d3d;
                border-radius: 5px;
            }
        """)
        info_layout = QVBoxLayout(info_frame)
        info_layout.setContentsMargins(10, 10, 10, 10)
        
        # 采集帧数
        self._frame_count_label = QLabel("已采集: 0 帧")
        self._frame_count_label.setStyleSheet("""
            QLabel {
                font-size: 12px;
                color: #ffffff;
            }
        """)
        info_layout.addWidget(self._frame_count_label)
        
        # 建议
        self._suggestion_label = QLabel("请开始采集数据")
        self._suggestion_label.setWordWrap(True)
        self._suggestion_label.setStyleSheet("""
            QLabel {
                font-size: 11px;
                color: #888888;
                padding: 5px;
                background-color: #1a1a1a;
                border-radius: 3px;
            }
        """)
        info_layout.addWidget(self._suggestion_label)
        
        # 状态
        self._status_label = QLabel("")
        self._status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._status_label.setStyleSheet("""
            QLabel {
                font-size: 12px;
                font-weight: bold;
                padding: 8px;
                border-radius: 3px;
            }
        """)
        info_layout.addWidget(self._status_label)
        
        layout.addWidget(info_frame)
        layout.addStretch()
    
    def _create_progress_row(self, label: str, tooltip: str):
        """创建进度条行"""
        layout = QHBoxLayout()
        layout.setSpacing(10)
        
        # 标签
        name_label = QLabel(label)
        name_label.setFixedWidth(80)
        name_label.setToolTip(tooltip)
        name_label.setStyleSheet("""
            QLabel {
                font-size: 11px;
                color: #cccccc;
            }
        """)
        layout.addWidget(name_label)
        
        # 进度条
        bar = ColoredProgressBar()
        bar.setMinimum(0)
        bar.setMaximum(100)
        bar.setValue(0)
        bar.setToolTip(tooltip)
        layout.addWidget(bar)
        
        return layout, bar
    
    def update_coverage(self, metrics: CoverageMetrics, frame_count: int):
        """
        更新覆盖率显示
        
        Args:
            metrics: 覆盖率指标
            frame_count: 已采集帧数
        """
        # 更新进度条
        self._x_bar.setValue(int(metrics.x_coverage * 100))
        self._y_bar.setValue(int(metrics.y_coverage * 100))
        self._size_bar.setValue(int(metrics.size_coverage * 100))
        self._skew_bar.setValue(int(metrics.skew_coverage * 100))
        
        # 更新帧数
        self._frame_count_label.setText(f"已采集: {frame_count} 帧")
        
        # 检查是否达到阈值
        x_ok = metrics.x_coverage * 100 >= self._thresholds['x']
        y_ok = metrics.y_coverage * 100 >= self._thresholds['y']
        size_ok = metrics.size_coverage * 100 >= self._thresholds['size']
        skew_ok = metrics.skew_coverage * 100 >= self._thresholds['skew']
        
        all_ok = x_ok and y_ok and size_ok and skew_ok and frame_count >= 10
        
        if all_ok:
            self._status_label.setText("✓ 数据充足，可以开始标定")
            self._status_label.setStyleSheet("""
                QLabel {
                    font-size: 12px;
                    font-weight: bold;
                    padding: 8px;
                    border-radius: 3px;
                    background-color: #1b5e20;
                    color: #81c784;
                }
            """)
            self.ready_for_calibration.emit()
        else:
            self._status_label.setText("继续采集更多数据...")
            self._status_label.setStyleSheet("""
                QLabel {
                    font-size: 12px;
                    font-weight: bold;
                    padding: 8px;
                    border-radius: 3px;
                    background-color: #4a4a00;
                    color: #ffeb3b;
                }
            """)
    
    def set_suggestion(self, suggestion: str):
        """设置建议文字"""
        self._suggestion_label.setText(suggestion)
    
    def reset(self):
        """重置所有进度"""
        self._x_bar.setValue(0)
        self._y_bar.setValue(0)
        self._size_bar.setValue(0)
        self._skew_bar.setValue(0)
        self._frame_count_label.setText("已采集: 0 帧")
        self._suggestion_label.setText("请开始采集数据")
        self._status_label.setText("")
    
    def set_thresholds(
        self,
        x: int = 60,
        y: int = 60,
        size: int = 40,
        skew: int = 30
    ):
        """设置阈值"""
        self._thresholds = {
            'x': x,
            'y': y,
            'size': size,
            'skew': skew
        }
