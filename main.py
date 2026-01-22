#!/usr/bin/env python3
"""
单目/双目相机标定工具
Camera Calibration Tool for Mono and Stereo Cameras

功能特点:
- 支持单目相机内参标定
- 支持双目相机内外参标定
- 支持多种标定板：棋盘格、圆形、ChArUco
- ROS风格的数据采集引导（X/Y/Size/Skew覆盖率）
- 支持USB摄像头和Intel RealSense相机
- 实时预览和检测结果显示

使用方法:
    python main.py

依赖:
    pip install -r requirements.txt
"""

import sys
import os

# 添加src目录到路径
src_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src')
if src_path not in sys.path:
    sys.path.insert(0, src_path)

from PyQt6.QtWidgets import QApplication
from PyQt6.QtCore import Qt
from ui import MainWindow


def main():
    """主程序入口"""
    # 启用高DPI支持
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    
    app = QApplication(sys.argv)
    app.setApplicationName("相机标定工具")
    app.setApplicationVersion("1.0.0")
    app.setOrganizationName("CameraCalibration")
    
    # 设置应用样式
    app.setStyle("Fusion")
    
    # 创建并显示主窗口
    window = MainWindow()
    window.show()
    
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
