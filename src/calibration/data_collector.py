"""
数据采集策略模块
实现ROS风格的X/Y/Size/Skew覆盖率计算
"""

import numpy as np
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass, field
from enum import Enum
import cv2

from .board_detector import DetectionResult, BoardDetector


@dataclass
class CoverageMetrics:
    """覆盖率指标数据类"""
    x_coverage: float = 0.0  # X方向覆盖率 (0-1)
    y_coverage: float = 0.0  # Y方向覆盖率 (0-1)
    size_coverage: float = 0.0  # 尺寸覆盖率 (0-1)
    skew_coverage: float = 0.0  # 倾斜覆盖率 (0-1)
    
    @property
    def overall(self) -> float:
        """计算总体覆盖率"""
        return (self.x_coverage + self.y_coverage + 
                self.size_coverage + self.skew_coverage) / 4.0
    
    @property
    def is_sufficient(self) -> bool:
        """检查覆盖率是否足够进行标定"""
        return (
            self.x_coverage >= 0.5 and
            self.y_coverage >= 0.5 and
            self.size_coverage >= 0.3 and
            self.skew_coverage >= 0.2
        )
    
    def to_dict(self) -> Dict[str, float]:
        """转换为字典"""
        return {
            'x_coverage': self.x_coverage,
            'y_coverage': self.y_coverage,
            'size_coverage': self.size_coverage,
            'skew_coverage': self.skew_coverage,
            'overall': self.overall
        }


@dataclass
class CollectedSample:
    """采集的样本数据"""
    corners: np.ndarray  # 角点坐标
    object_points: np.ndarray  # 对应的物体坐标
    image_size: Tuple[int, int]  # 图像尺寸
    board_area: float  # 标定板面积
    center: Tuple[float, float]  # 标定板中心
    skew: Tuple[float, float]  # 倾斜程度 (horizontal, vertical)
    timestamp: float = 0.0  # 时间戳
    ids: Optional[np.ndarray] = None  # ChArUco ID


class DataCollector:
    """
    数据采集器
    
    管理标定数据的采集，实时计算覆盖率指标，
    提供类似ROS camera_calibration的数据质量评估。
    """
    
    def __init__(
        self,
        image_size: Tuple[int, int],
        min_x_coverage: float = 0.6,
        min_y_coverage: float = 0.6,
        min_size_coverage: float = 0.4,
        min_skew_coverage: float = 0.3,
        min_frames: int = 15
    ):
        """
        初始化数据采集器
        
        Args:
            image_size: 图像尺寸 (width, height)
            min_x_coverage: 最小X覆盖率阈值
            min_y_coverage: 最小Y覆盖率阈值
            min_size_coverage: 最小尺寸覆盖率阈值
            min_skew_coverage: 最小倾斜覆盖率阈值
            min_frames: 最小采集帧数
        """
        self.image_size = image_size
        self.min_x_coverage = min_x_coverage
        self.min_y_coverage = min_y_coverage
        self.min_size_coverage = min_size_coverage
        self.min_skew_coverage = min_skew_coverage
        self.min_frames = min_frames
        
        # 采集的样本列表
        self._samples: List[CollectedSample] = []
        
        # 用于覆盖率计算的分桶
        self._x_bins = 8  # X方向分桶数
        self._y_bins = 6  # Y方向分桶数
        self._size_bins = 5  # 尺寸分桶数
        self._skew_bins = 8  # 倾斜分桶数
        
        # 已覆盖的桶
        self._x_covered = set()
        self._y_covered = set()
        self._size_covered = set()
        self._skew_covered = set()
    
    @property
    def sample_count(self) -> int:
        """获取已采集的样本数量"""
        return len(self._samples)
    
    @property
    def samples(self) -> List[CollectedSample]:
        """获取所有样本"""
        return self._samples.copy()
    
    def add_sample(
        self,
        result: DetectionResult,
        object_points: np.ndarray,
        timestamp: float = 0.0
    ) -> bool:
        """
        添加一个检测结果到采集器
        
        Args:
            result: 标定板检测结果
            object_points: 物体坐标点
            timestamp: 时间戳
            
        Returns:
            bool: 是否成功添加（如果是重复样本可能被拒绝）
        """
        if not result.success or result.corners is None:
            return False
        
        # 计算倾斜程度
        skew = self._compute_skew(result.corners)
        
        # 创建样本
        sample = CollectedSample(
            corners=result.corners.copy(),
            object_points=object_points.copy(),
            image_size=self.image_size,
            board_area=result.board_area,
            center=result.center,
            skew=skew,
            timestamp=timestamp,
            ids=result.ids.copy() if result.ids is not None else None
        )
        
        # 更新覆盖桶
        self._update_coverage_bins(sample)
        
        # 添加样本
        self._samples.append(sample)
        
        return True
    
    def _compute_skew(self, corners: np.ndarray) -> Tuple[float, float]:
        """
        计算标定板的倾斜程度
        
        通过分析角点四边形的变形来估计倾斜。
        返回水平和垂直方向的倾斜度（-1到1）。
        """
        pts = corners.reshape(-1, 2)
        
        if len(pts) < 4:
            return (0.0, 0.0)
        
        # 获取四个角点（假设角点按行列排列）
        # 使用最外围的四个点
        hull = cv2.convexHull(pts.astype(np.float32), returnPoints=True)
        
        if len(hull) < 4:
            return (0.0, 0.0)
        
        # 找到最接近四个角的点
        hull_pts = hull.reshape(-1, 2)
        
        # 计算包围盒
        min_x, min_y = pts.min(axis=0)
        max_x, max_y = pts.max(axis=0)
        
        # 计算左右边的长度比（水平倾斜）
        left_pts = pts[pts[:, 0] < (min_x + max_x) / 2]
        right_pts = pts[pts[:, 0] >= (min_x + max_x) / 2]
        
        if len(left_pts) > 1 and len(right_pts) > 1:
            left_height = left_pts[:, 1].max() - left_pts[:, 1].min()
            right_height = right_pts[:, 1].max() - right_pts[:, 1].min()
            
            if max(left_height, right_height) > 0:
                h_skew = (right_height - left_height) / max(left_height, right_height)
            else:
                h_skew = 0.0
        else:
            h_skew = 0.0
        
        # 计算上下边的长度比（垂直倾斜）
        top_pts = pts[pts[:, 1] < (min_y + max_y) / 2]
        bottom_pts = pts[pts[:, 1] >= (min_y + max_y) / 2]
        
        if len(top_pts) > 1 and len(bottom_pts) > 1:
            top_width = top_pts[:, 0].max() - top_pts[:, 0].min()
            bottom_width = bottom_pts[:, 0].max() - bottom_pts[:, 0].min()
            
            if max(top_width, bottom_width) > 0:
                v_skew = (bottom_width - top_width) / max(top_width, bottom_width)
            else:
                v_skew = 0.0
        else:
            v_skew = 0.0
        
        return (float(np.clip(h_skew, -1, 1)), float(np.clip(v_skew, -1, 1)))
    
    def _update_coverage_bins(self, sample: CollectedSample):
        """更新覆盖率桶"""
        width, height = self.image_size
        
        # X覆盖率：中心点的X位置
        x_bin = int(sample.center[0] / width * self._x_bins)
        x_bin = max(0, min(self._x_bins - 1, x_bin))
        self._x_covered.add(x_bin)
        
        # Y覆盖率：中心点的Y位置
        y_bin = int(sample.center[1] / height * self._y_bins)
        y_bin = max(0, min(self._y_bins - 1, y_bin))
        self._y_covered.add(y_bin)
        
        # 尺寸覆盖率：标定板面积占图像面积的比例
        image_area = width * height
        area_ratio = sample.board_area / image_area
        # 面积比例范围约 0.01 到 0.5
        size_bin = int(min(area_ratio / 0.1, 1.0) * self._size_bins)
        size_bin = max(0, min(self._size_bins - 1, size_bin))
        self._size_covered.add(size_bin)
        
        # 倾斜覆盖率：基于水平和垂直倾斜的组合
        h_skew, v_skew = sample.skew
        # 将倾斜映射到桶
        skew_angle = np.arctan2(v_skew, h_skew) + np.pi  # 0 到 2*pi
        skew_bin = int(skew_angle / (2 * np.pi) * self._skew_bins)
        skew_bin = max(0, min(self._skew_bins - 1, skew_bin))
        self._skew_covered.add(skew_bin)
    
    def get_coverage(self) -> CoverageMetrics:
        """
        计算当前的覆盖率指标
        
        Returns:
            CoverageMetrics: 覆盖率指标
        """
        if len(self._samples) == 0:
            return CoverageMetrics()
        
        x_coverage = len(self._x_covered) / self._x_bins
        y_coverage = len(self._y_covered) / self._y_bins
        size_coverage = len(self._size_covered) / self._size_bins
        skew_coverage = len(self._skew_covered) / self._skew_bins
        
        return CoverageMetrics(
            x_coverage=x_coverage,
            y_coverage=y_coverage,
            size_coverage=size_coverage,
            skew_coverage=skew_coverage
        )
    
    def is_ready_for_calibration(self) -> bool:
        """检查是否可以开始标定"""
        if len(self._samples) < self.min_frames:
            return False
        
        coverage = self.get_coverage()
        return (
            coverage.x_coverage >= self.min_x_coverage and
            coverage.y_coverage >= self.min_y_coverage and
            coverage.size_coverage >= self.min_size_coverage and
            coverage.skew_coverage >= self.min_skew_coverage
        )
    
    def get_suggestion(self) -> str:
        """
        获取数据采集建议
        
        返回用户应该如何移动标定板的建议。
        """
        if len(self._samples) < 3:
            return "请将标定板放在相机视野中，确保完整可见"
        
        coverage = self.get_coverage()
        suggestions = []
        
        # X方向建议
        if coverage.x_coverage < self.min_x_coverage:
            uncovered_x = set(range(self._x_bins)) - self._x_covered
            if any(b < self._x_bins // 2 for b in uncovered_x):
                suggestions.append("将标定板移到画面左侧")
            if any(b >= self._x_bins // 2 for b in uncovered_x):
                suggestions.append("将标定板移到画面右侧")
        
        # Y方向建议
        if coverage.y_coverage < self.min_y_coverage:
            uncovered_y = set(range(self._y_bins)) - self._y_covered
            if any(b < self._y_bins // 2 for b in uncovered_y):
                suggestions.append("将标定板移到画面上方")
            if any(b >= self._y_bins // 2 for b in uncovered_y):
                suggestions.append("将标定板移到画面下方")
        
        # 尺寸建议
        if coverage.size_coverage < self.min_size_coverage:
            uncovered_size = set(range(self._size_bins)) - self._size_covered
            if any(b < self._size_bins // 2 for b in uncovered_size):
                suggestions.append("将标定板靠近相机（使其更大）")
            if any(b >= self._size_bins // 2 for b in uncovered_size):
                suggestions.append("将标定板远离相机（使其更小）")
        
        # 倾斜建议
        if coverage.skew_coverage < self.min_skew_coverage:
            suggestions.append("倾斜标定板（向左/右/上/下倾斜）")
        
        if not suggestions:
            if self.is_ready_for_calibration():
                return "数据充足，可以开始标定！"
            else:
                return f"继续采集更多数据（当前 {len(self._samples)} 帧，需要至少 {self.min_frames} 帧）"
        
        return "建议: " + "；".join(suggestions[:2])  # 最多显示2条建议
    
    def undo_last(self) -> bool:
        """撤销最后一次采集"""
        if len(self._samples) == 0:
            return False
        
        self._samples.pop()
        
        # 重新计算覆盖桶
        self._recalculate_coverage_bins()
        
        return True
    
    def clear(self):
        """清空所有采集数据"""
        self._samples.clear()
        self._x_covered.clear()
        self._y_covered.clear()
        self._size_covered.clear()
        self._skew_covered.clear()
    
    def _recalculate_coverage_bins(self):
        """重新计算所有覆盖桶"""
        self._x_covered.clear()
        self._y_covered.clear()
        self._size_covered.clear()
        self._skew_covered.clear()
        
        for sample in self._samples:
            self._update_coverage_bins(sample)
    
    def get_calibration_data(self) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """
        获取用于标定的数据
        
        Returns:
            Tuple: (object_points_list, image_points_list)
        """
        obj_points = [s.object_points for s in self._samples]
        img_points = [s.corners for s in self._samples]
        
        return obj_points, img_points
    
    def get_coverage_visualization(
        self,
        width: int = 400,
        height: int = 300
    ) -> np.ndarray:
        """
        生成覆盖率可视化图像
        
        显示已采集样本在图像平面上的分布。
        """
        vis = np.zeros((height, width, 3), dtype=np.uint8)
        vis[:] = (40, 40, 40)  # 深灰色背景
        
        if len(self._samples) == 0:
            return vis
        
        # 绘制网格
        for i in range(1, self._x_bins):
            x = int(i * width / self._x_bins)
            cv2.line(vis, (x, 0), (x, height), (60, 60, 60), 1)
        
        for i in range(1, self._y_bins):
            y = int(i * height / self._y_bins)
            cv2.line(vis, (0, y), (width, y), (60, 60, 60), 1)
        
        # 绘制已覆盖的区域
        img_width, img_height = self.image_size
        
        for sample in self._samples:
            # 将中心点映射到可视化图像
            cx = int(sample.center[0] / img_width * width)
            cy = int(sample.center[1] / img_height * height)
            
            # 根据面积确定圆的大小
            radius = int(np.sqrt(sample.board_area / (img_width * img_height)) * 50) + 5
            radius = max(5, min(30, radius))
            
            # 根据倾斜程度确定颜色
            h_skew, v_skew = sample.skew
            # 将倾斜映射到色相
            hue = int((np.arctan2(v_skew, h_skew) + np.pi) / (2 * np.pi) * 180)
            color_hsv = np.uint8([[[hue, 200, 200]]])
            color_bgr = cv2.cvtColor(color_hsv, cv2.COLOR_HSV2BGR)[0, 0]
            color = (int(color_bgr[0]), int(color_bgr[1]), int(color_bgr[2]))
            
            cv2.circle(vis, (cx, cy), radius, color, -1)
            cv2.circle(vis, (cx, cy), radius, (255, 255, 255), 1)
        
        return vis


class StereoDataCollector:
    """
    双目数据采集器
    
    同时管理左右相机的数据采集，确保数据同步。
    """
    
    def __init__(
        self,
        image_size: Tuple[int, int],
        **kwargs
    ):
        """
        初始化双目数据采集器
        
        Args:
            image_size: 图像尺寸
            **kwargs: 传递给DataCollector的参数
        """
        self.left_collector = DataCollector(image_size, **kwargs)
        self.right_collector = DataCollector(image_size, **kwargs)
        
        # 同步的样本对
        self._sample_pairs: List[Tuple[CollectedSample, CollectedSample]] = []
    
    @property
    def sample_count(self) -> int:
        """获取同步样本对数量"""
        return len(self._sample_pairs)
    
    def add_sample_pair(
        self,
        left_result: DetectionResult,
        right_result: DetectionResult,
        left_obj_points: np.ndarray,
        right_obj_points: np.ndarray,
        timestamp: float = 0.0
    ) -> bool:
        """
        添加一对同步的检测结果
        
        Args:
            left_result: 左相机检测结果
            right_result: 右相机检测结果
            left_obj_points: 左相机物体坐标
            right_obj_points: 右相机物体坐标
            timestamp: 时间戳
            
        Returns:
            bool: 是否成功添加
        """
        # 两个相机都必须检测到
        if not left_result.success or not right_result.success:
            return False
        
        # 添加到各自的采集器
        left_added = self.left_collector.add_sample(
            left_result, left_obj_points, timestamp
        )
        right_added = self.right_collector.add_sample(
            right_result, right_obj_points, timestamp
        )
        
        if left_added and right_added:
            # 保存样本对
            left_sample = self.left_collector._samples[-1]
            right_sample = self.right_collector._samples[-1]
            self._sample_pairs.append((left_sample, right_sample))
            return True
        
        # 如果只有一个添加成功，撤销
        if left_added:
            self.left_collector.undo_last()
        if right_added:
            self.right_collector.undo_last()
        
        return False
    
    def get_coverage(self) -> Tuple[CoverageMetrics, CoverageMetrics]:
        """获取左右相机的覆盖率"""
        return (
            self.left_collector.get_coverage(),
            self.right_collector.get_coverage()
        )
    
    def is_ready_for_calibration(self) -> bool:
        """检查是否可以开始标定"""
        return (
            self.left_collector.is_ready_for_calibration() and
            self.right_collector.is_ready_for_calibration()
        )
    
    def get_suggestion(self) -> str:
        """获取采集建议"""
        left_coverage = self.left_collector.get_coverage()
        right_coverage = self.right_collector.get_coverage()
        
        # 返回覆盖率较低的那个相机的建议
        if left_coverage.overall < right_coverage.overall:
            return f"[左相机] {self.left_collector.get_suggestion()}"
        else:
            return f"[右相机] {self.right_collector.get_suggestion()}"
    
    def undo_last(self) -> bool:
        """撤销最后一次采集"""
        if len(self._sample_pairs) == 0:
            return False
        
        self._sample_pairs.pop()
        self.left_collector.undo_last()
        self.right_collector.undo_last()
        
        return True
    
    def clear(self):
        """清空所有数据"""
        self._sample_pairs.clear()
        self.left_collector.clear()
        self.right_collector.clear()
    
    def get_calibration_data(self) -> Tuple[
        List[np.ndarray],  # object_points
        List[np.ndarray],  # left_image_points
        List[np.ndarray]   # right_image_points
    ]:
        """获取用于双目标定的数据"""
        obj_points = [pair[0].object_points for pair in self._sample_pairs]
        left_points = [pair[0].corners for pair in self._sample_pairs]
        right_points = [pair[1].corners for pair in self._sample_pairs]
        
        return obj_points, left_points, right_points
