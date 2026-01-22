"""
结果展示对话框
显示标定结果和验证效果
"""

from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QTabWidget, QWidget, QTextEdit,
    QTableWidget, QTableWidgetItem, QHeaderView,
    QFileDialog, QMessageBox, QGroupBox
)
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QImage, QPixmap
import numpy as np
import cv2
from typing import Optional, Union

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from calibration import MonoCalibrationResult, StereoCalibrationResult


class ResultDialog(QDialog):
    """
    标定结果对话框
    
    显示标定参数、误差统计和校正效果预览。
    """
    
    def __init__(
        self,
        result: Union[MonoCalibrationResult, StereoCalibrationResult],
        parent=None
    ):
        super().__init__(parent)
        self._result = result
        self._is_stereo = isinstance(result, StereoCalibrationResult)
        
        self.setWindowTitle("标定结果")
        self.setMinimumSize(700, 500)
        self.setStyleSheet("""
            QDialog {
                background-color: #1e1e1e;
            }
            QLabel {
                color: #ffffff;
            }
            QTabWidget::pane {
                border: 1px solid #3d3d3d;
                background-color: #252525;
            }
            QTabBar::tab {
                background-color: #2d2d2d;
                color: #cccccc;
                padding: 8px 20px;
                border: 1px solid #3d3d3d;
                border-bottom: none;
            }
            QTabBar::tab:selected {
                background-color: #252525;
                color: #ffffff;
            }
        """)
        
        self._setup_ui()
    
    def _setup_ui(self):
        """初始化UI"""
        layout = QVBoxLayout(self)
        
        # 状态标题
        status_layout = QHBoxLayout()
        
        if self._result.success:
            status_label = QLabel("✓ 标定成功")
            status_label.setStyleSheet("""
                QLabel {
                    font-size: 18px;
                    font-weight: bold;
                    color: #4CAF50;
                    padding: 10px;
                }
            """)
        else:
            status_label = QLabel("✗ 标定失败")
            status_label.setStyleSheet("""
                QLabel {
                    font-size: 18px;
                    font-weight: bold;
                    color: #f44336;
                    padding: 10px;
                }
            """)
        
        status_layout.addWidget(status_label)
        
        # RMS误差
        rms_label = QLabel(f"RMS误差: {self._result.rms_error:.4f} 像素")
        rms_label.setStyleSheet("""
            QLabel {
                font-size: 14px;
                color: #888888;
                padding: 10px;
            }
        """)
        status_layout.addWidget(rms_label)
        status_layout.addStretch()
        
        layout.addLayout(status_layout)
        
        # 选项卡
        tab_widget = QTabWidget()
        
        # 内参选项卡
        intrinsic_tab = self._create_intrinsic_tab()
        tab_widget.addTab(intrinsic_tab, "内参")
        
        # 如果是双目，添加外参选项卡
        if self._is_stereo:
            extrinsic_tab = self._create_extrinsic_tab()
            tab_widget.addTab(extrinsic_tab, "外参")
        
        # 畸变系数选项卡
        distortion_tab = self._create_distortion_tab()
        tab_widget.addTab(distortion_tab, "畸变系数")
        
        layout.addWidget(tab_widget)
        
        # 按钮
        btn_layout = QHBoxLayout()
        btn_layout.addStretch()
        
        save_btn = QPushButton("保存结果")
        save_btn.setStyleSheet(self._get_button_style("#4CAF50"))
        save_btn.clicked.connect(self._save_result)
        btn_layout.addWidget(save_btn)
        
        close_btn = QPushButton("关闭")
        close_btn.setStyleSheet(self._get_button_style("#666666"))
        close_btn.clicked.connect(self.close)
        btn_layout.addWidget(close_btn)
        
        layout.addLayout(btn_layout)
    
    def _create_intrinsic_tab(self) -> QWidget:
        """创建内参选项卡"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        if self._is_stereo:
            # 双目：显示左右相机内参
            left_group = QGroupBox("左相机内参")
            left_group.setStyleSheet(self._get_group_style())
            left_layout = QVBoxLayout(left_group)
            left_table = self._create_matrix_table(
                self._result.camera_matrix_left,
                ["fx", "0", "cx"],
                ["0", "fy", "cy"],
                ["0", "0", "1"]
            )
            left_layout.addWidget(left_table)
            layout.addWidget(left_group)
            
            right_group = QGroupBox("右相机内参")
            right_group.setStyleSheet(self._get_group_style())
            right_layout = QVBoxLayout(right_group)
            right_table = self._create_matrix_table(
                self._result.camera_matrix_right,
                ["fx", "0", "cx"],
                ["0", "fy", "cy"],
                ["0", "0", "1"]
            )
            right_layout.addWidget(right_table)
            layout.addWidget(right_group)
        else:
            # 单目：显示内参
            group = QGroupBox("相机内参矩阵")
            group.setStyleSheet(self._get_group_style())
            group_layout = QVBoxLayout(group)
            
            table = self._create_matrix_table(
                self._result.camera_matrix,
                ["fx", "0", "cx"],
                ["0", "fy", "cy"],
                ["0", "0", "1"]
            )
            group_layout.addWidget(table)
            
            # 显示具体值
            info_layout = QHBoxLayout()
            info_layout.addWidget(QLabel(f"fx = {self._result.fx:.2f}"))
            info_layout.addWidget(QLabel(f"fy = {self._result.fy:.2f}"))
            info_layout.addWidget(QLabel(f"cx = {self._result.cx:.2f}"))
            info_layout.addWidget(QLabel(f"cy = {self._result.cy:.2f}"))
            group_layout.addLayout(info_layout)
            
            layout.addWidget(group)
        
        layout.addStretch()
        return widget
    
    def _create_extrinsic_tab(self) -> QWidget:
        """创建外参选项卡（双目专用）"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # 旋转矩阵
        r_group = QGroupBox("旋转矩阵 R")
        r_group.setStyleSheet(self._get_group_style())
        r_layout = QVBoxLayout(r_group)
        r_table = self._create_matrix_table(self._result.R)
        r_layout.addWidget(r_table)
        layout.addWidget(r_group)
        
        # 平移向量
        t_group = QGroupBox("平移向量 T (mm)")
        t_group.setStyleSheet(self._get_group_style())
        t_layout = QVBoxLayout(t_group)
        
        if self._result.T is not None:
            t_values = self._result.T.flatten()
            t_text = f"Tx = {t_values[0]:.2f}    Ty = {t_values[1]:.2f}    Tz = {t_values[2]:.2f}"
            t_label = QLabel(t_text)
            t_label.setStyleSheet("font-size: 13px;")
            t_layout.addWidget(t_label)
            
            baseline_label = QLabel(f"基线长度: {self._result.baseline:.2f} mm")
            baseline_label.setStyleSheet("font-size: 13px; color: #4CAF50;")
            t_layout.addWidget(baseline_label)
        
        layout.addWidget(t_group)
        
        layout.addStretch()
        return widget
    
    def _create_distortion_tab(self) -> QWidget:
        """创建畸变系数选项卡"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        if self._is_stereo:
            # 双目
            left_group = QGroupBox("左相机畸变系数")
            left_group.setStyleSheet(self._get_group_style())
            left_layout = QVBoxLayout(left_group)
            left_text = self._format_distortion(self._result.dist_coeffs_left)
            left_label = QLabel(left_text)
            left_label.setStyleSheet("font-family: monospace; font-size: 12px;")
            left_layout.addWidget(left_label)
            layout.addWidget(left_group)
            
            right_group = QGroupBox("右相机畸变系数")
            right_group.setStyleSheet(self._get_group_style())
            right_layout = QVBoxLayout(right_group)
            right_text = self._format_distortion(self._result.dist_coeffs_right)
            right_label = QLabel(right_text)
            right_label.setStyleSheet("font-family: monospace; font-size: 12px;")
            right_layout.addWidget(right_label)
            layout.addWidget(right_group)
        else:
            # 单目
            group = QGroupBox("畸变系数")
            group.setStyleSheet(self._get_group_style())
            group_layout = QVBoxLayout(group)
            
            text = self._format_distortion(self._result.dist_coeffs)
            label = QLabel(text)
            label.setStyleSheet("font-family: monospace; font-size: 12px;")
            group_layout.addWidget(label)
            
            layout.addWidget(group)
        
        layout.addStretch()
        return widget
    
    def _create_matrix_table(
        self,
        matrix: Optional[np.ndarray],
        *labels
    ) -> QTableWidget:
        """创建矩阵显示表格"""
        if matrix is None:
            table = QTableWidget(1, 1)
            table.setItem(0, 0, QTableWidgetItem("N/A"))
            return table
        
        rows, cols = matrix.shape
        table = QTableWidget(rows, cols)
        table.setStyleSheet("""
            QTableWidget {
                background-color: #2d2d2d;
                gridline-color: #3d3d3d;
                color: #ffffff;
            }
            QTableWidget::item {
                padding: 5px;
            }
            QHeaderView::section {
                background-color: #3d3d3d;
                color: #cccccc;
                padding: 5px;
                border: 1px solid #4d4d4d;
            }
        """)
        
        for i in range(rows):
            for j in range(cols):
                item = QTableWidgetItem(f"{matrix[i, j]:.4f}")
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                table.setItem(i, j, item)
        
        table.horizontalHeader().setVisible(False)
        table.verticalHeader().setVisible(False)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        
        return table
    
    def _format_distortion(self, dist: Optional[np.ndarray]) -> str:
        """格式化畸变系数"""
        if dist is None:
            return "N/A"
        
        coeffs = dist.flatten()
        names = ['k1', 'k2', 'p1', 'p2', 'k3', 'k4', 'k5', 'k6']
        
        lines = []
        for i, value in enumerate(coeffs):
            name = names[i] if i < len(names) else f'c{i}'
            lines.append(f"{name} = {value:+.6f}")
        
        return '\n'.join(lines)
    
    def _save_result(self):
        """保存结果"""
        file_filter = "YAML文件 (*.yaml);;JSON文件 (*.json);;OpenCV格式 (*.yml)"
        filepath, selected_filter = QFileDialog.getSaveFileName(
            self, "保存标定结果", "", file_filter
        )
        
        if not filepath:
            return
        
        try:
            if "YAML" in selected_filter or filepath.endswith('.yaml'):
                self._result.save(filepath, 'yaml')
            elif "JSON" in selected_filter or filepath.endswith('.json'):
                self._result.save(filepath, 'json')
            else:
                self._result.save(filepath, 'opencv')
            
            QMessageBox.information(
                self, "保存成功",
                f"标定结果已保存到:\n{filepath}"
            )
        except Exception as e:
            QMessageBox.critical(
                self, "保存失败",
                f"保存失败: {e}"
            )
    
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
    
    def _get_button_style(self, color: str) -> str:
        """获取按钮样式"""
        return f"""
            QPushButton {{
                background-color: {color};
                border: none;
                border-radius: 4px;
                padding: 8px 20px;
                color: #ffffff;
                font-weight: bold;
                font-size: 12px;
            }}
            QPushButton:hover {{
                background-color: {self._lighten_color(color)};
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


class VerificationDialog(QDialog):
    """
    校正效果验证对话框
    
    显示校正前后的对比图像。
    """
    
    def __init__(
        self,
        original_left: np.ndarray,
        original_right: Optional[np.ndarray],
        rectified_left: np.ndarray,
        rectified_right: Optional[np.ndarray],
        parent=None
    ):
        super().__init__(parent)
        
        self._original_left = original_left
        self._original_right = original_right
        self._rectified_left = rectified_left
        self._rectified_right = rectified_right
        self._is_stereo = original_right is not None
        
        self.setWindowTitle("校正效果验证")
        self.setMinimumSize(900, 600)
        self.setStyleSheet("""
            QDialog {
                background-color: #1e1e1e;
            }
            QLabel {
                color: #ffffff;
            }
        """)
        
        self._setup_ui()
    
    def _setup_ui(self):
        """初始化UI"""
        layout = QVBoxLayout(self)
        
        # 标签
        title = QLabel("校正效果验证" + (" - 绿色水平线应穿过对应点" if self._is_stereo else ""))
        title.setStyleSheet("font-size: 14px; font-weight: bold; padding: 10px;")
        layout.addWidget(title)
        
        # 图像显示
        if self._is_stereo:
            # 双目：显示带极线的拼接图
            combined = self._create_stereo_visualization()
            img_label = self._create_image_label(combined)
            layout.addWidget(img_label)
        else:
            # 单目：显示原图和校正后对比
            compare_layout = QHBoxLayout()
            
            original_label = self._create_image_label(self._original_left, "原图")
            compare_layout.addWidget(original_label)
            
            rectified_label = self._create_image_label(self._rectified_left, "校正后")
            compare_layout.addWidget(rectified_label)
            
            layout.addLayout(compare_layout)
        
        # 关闭按钮
        close_btn = QPushButton("关闭")
        close_btn.setStyleSheet("""
            QPushButton {
                background-color: #666666;
                border: none;
                border-radius: 4px;
                padding: 8px 20px;
                color: #ffffff;
                font-weight: bold;
            }
        """)
        close_btn.clicked.connect(self.close)
        layout.addWidget(close_btn, alignment=Qt.AlignmentFlag.AlignCenter)
    
    def _create_stereo_visualization(self) -> np.ndarray:
        """创建双目可视化图像"""
        # 拼接左右图像
        combined = np.hstack((self._rectified_left, self._rectified_right))
        
        # 绘制水平极线
        for y in range(0, combined.shape[0], 30):
            cv2.line(combined, (0, y), (combined.shape[1], y), (0, 255, 0), 1)
        
        return combined
    
    def _create_image_label(
        self,
        image: np.ndarray,
        title: str = ""
    ) -> QWidget:
        """创建图像显示标签"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(5, 5, 5, 5)
        
        if title:
            title_label = QLabel(title)
            title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            title_label.setStyleSheet("font-weight: bold;")
            layout.addWidget(title_label)
        
        # 转换图像
        if len(image.shape) == 3:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            q_img = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888)
        else:
            h, w = image.shape
            q_img = QImage(image.data, w, h, w, QImage.Format.Format_Grayscale8)
        
        pixmap = QPixmap.fromImage(q_img)
        
        img_label = QLabel()
        img_label.setPixmap(pixmap.scaled(
            800, 500,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        ))
        img_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(img_label)
        
        return widget
