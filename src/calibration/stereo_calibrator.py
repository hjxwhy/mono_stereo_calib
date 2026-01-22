"""
双目相机标定模块
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass
import yaml
import json
from pathlib import Path

from .mono_calibrator import MonoCalibrationResult, MonoCalibrator


@dataclass
class StereoCalibrationResult:
    """双目标定结果"""
    success: bool
    rms_error: float = 0.0
    
    # 左相机内参
    camera_matrix_left: Optional[np.ndarray] = None
    dist_coeffs_left: Optional[np.ndarray] = None
    
    # 右相机内参
    camera_matrix_right: Optional[np.ndarray] = None
    dist_coeffs_right: Optional[np.ndarray] = None
    
    # 外参
    R: Optional[np.ndarray] = None  # 旋转矩阵 (3x3)
    T: Optional[np.ndarray] = None  # 平移向量 (3x1)
    E: Optional[np.ndarray] = None  # 本质矩阵
    F: Optional[np.ndarray] = None  # 基础矩阵
    
    # 校正参数
    R1: Optional[np.ndarray] = None  # 左相机校正旋转
    R2: Optional[np.ndarray] = None  # 右相机校正旋转
    P1: Optional[np.ndarray] = None  # 左相机投影矩阵
    P2: Optional[np.ndarray] = None  # 右相机投影矩阵
    Q: Optional[np.ndarray] = None   # 视差到深度映射矩阵
    
    image_size: Tuple[int, int] = (0, 0)
    
    # ROI
    roi_left: Optional[Tuple[int, int, int, int]] = None
    roi_right: Optional[Tuple[int, int, int, int]] = None
    
    @property
    def baseline(self) -> float:
        """基线长度 (mm)"""
        if self.T is not None:
            return float(np.linalg.norm(self.T))
        return 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        result = {
            'success': self.success,
            'rms_error': self.rms_error,
            'image_size': list(self.image_size),
            'baseline': self.baseline,
        }
        
        if self.camera_matrix_left is not None:
            result['camera_matrix_left'] = self.camera_matrix_left.tolist()
        if self.dist_coeffs_left is not None:
            result['dist_coeffs_left'] = self.dist_coeffs_left.flatten().tolist()
        
        if self.camera_matrix_right is not None:
            result['camera_matrix_right'] = self.camera_matrix_right.tolist()
        if self.dist_coeffs_right is not None:
            result['dist_coeffs_right'] = self.dist_coeffs_right.flatten().tolist()
        
        if self.R is not None:
            result['R'] = self.R.tolist()
        if self.T is not None:
            result['T'] = self.T.flatten().tolist()
        if self.E is not None:
            result['E'] = self.E.tolist()
        if self.F is not None:
            result['F'] = self.F.tolist()
        
        if self.R1 is not None:
            result['R1'] = self.R1.tolist()
        if self.R2 is not None:
            result['R2'] = self.R2.tolist()
        if self.P1 is not None:
            result['P1'] = self.P1.tolist()
        if self.P2 is not None:
            result['P2'] = self.P2.tolist()
        if self.Q is not None:
            result['Q'] = self.Q.tolist()
        
        if self.roi_left is not None:
            result['roi_left'] = list(self.roi_left)
        if self.roi_right is not None:
            result['roi_right'] = list(self.roi_right)
        
        return result
    
    def save(self, filepath: str, format: str = 'yaml'):
        """
        保存标定结果
        
        Args:
            filepath: 文件路径
            format: 'yaml' 或 'json' 或 'opencv'
        """
        path = Path(filepath)
        
        if format == 'opencv':
            fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_WRITE)
            fs.write('image_width', self.image_size[0])
            fs.write('image_height', self.image_size[1])
            fs.write('camera_matrix_left', self.camera_matrix_left)
            fs.write('dist_coeffs_left', self.dist_coeffs_left)
            fs.write('camera_matrix_right', self.camera_matrix_right)
            fs.write('dist_coeffs_right', self.dist_coeffs_right)
            fs.write('R', self.R)
            fs.write('T', self.T)
            fs.write('E', self.E)
            fs.write('F', self.F)
            fs.write('R1', self.R1)
            fs.write('R2', self.R2)
            fs.write('P1', self.P1)
            fs.write('P2', self.P2)
            fs.write('Q', self.Q)
            fs.write('rms_error', self.rms_error)
            fs.release()
        
        elif format == 'yaml':
            data = self.to_dict()
            with open(path, 'w') as f:
                yaml.dump(data, f, default_flow_style=False, allow_unicode=True)
        
        elif format == 'json':
            data = self.to_dict()
            with open(path, 'w') as f:
                json.dump(data, f, indent=2)
        
        else:
            raise ValueError(f"不支持的格式: {format}")
    
    @classmethod
    def load(cls, filepath: str) -> 'StereoCalibrationResult':
        """从文件加载标定结果"""
        path = Path(filepath)
        
        if path.suffix in ['.yaml', '.yml']:
            fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
            if not fs.isOpened():
                with open(path, 'r') as f:
                    data = yaml.safe_load(f)
                
                return cls._from_dict(data)
            else:
                result = cls(
                    success=True,
                    rms_error=fs.getNode('rms_error').real(),
                    camera_matrix_left=fs.getNode('camera_matrix_left').mat(),
                    dist_coeffs_left=fs.getNode('dist_coeffs_left').mat(),
                    camera_matrix_right=fs.getNode('camera_matrix_right').mat(),
                    dist_coeffs_right=fs.getNode('dist_coeffs_right').mat(),
                    R=fs.getNode('R').mat(),
                    T=fs.getNode('T').mat(),
                    E=fs.getNode('E').mat(),
                    F=fs.getNode('F').mat(),
                    R1=fs.getNode('R1').mat(),
                    R2=fs.getNode('R2').mat(),
                    P1=fs.getNode('P1').mat(),
                    P2=fs.getNode('P2').mat(),
                    Q=fs.getNode('Q').mat(),
                    image_size=(
                        int(fs.getNode('image_width').real()),
                        int(fs.getNode('image_height').real())
                    )
                )
                fs.release()
                return result
        
        elif path.suffix == '.json':
            with open(path, 'r') as f:
                data = json.load(f)
            return cls._from_dict(data)
        
        else:
            raise ValueError(f"不支持的文件格式: {path.suffix}")
    
    @classmethod
    def _from_dict(cls, data: Dict[str, Any]) -> 'StereoCalibrationResult':
        """从字典创建结果对象"""
        return cls(
            success=data.get('success', True),
            rms_error=data.get('rms_error', 0.0),
            camera_matrix_left=np.array(data['camera_matrix_left']) if 'camera_matrix_left' in data else None,
            dist_coeffs_left=np.array(data['dist_coeffs_left']) if 'dist_coeffs_left' in data else None,
            camera_matrix_right=np.array(data['camera_matrix_right']) if 'camera_matrix_right' in data else None,
            dist_coeffs_right=np.array(data['dist_coeffs_right']) if 'dist_coeffs_right' in data else None,
            R=np.array(data['R']) if 'R' in data else None,
            T=np.array(data['T']) if 'T' in data else None,
            E=np.array(data['E']) if 'E' in data else None,
            F=np.array(data['F']) if 'F' in data else None,
            R1=np.array(data['R1']) if 'R1' in data else None,
            R2=np.array(data['R2']) if 'R2' in data else None,
            P1=np.array(data['P1']) if 'P1' in data else None,
            P2=np.array(data['P2']) if 'P2' in data else None,
            Q=np.array(data['Q']) if 'Q' in data else None,
            image_size=tuple(data.get('image_size', (0, 0))),
            roi_left=tuple(data['roi_left']) if 'roi_left' in data else None,
            roi_right=tuple(data['roi_right']) if 'roi_right' in data else None
        )


class StereoCalibrator:
    """
    双目相机标定器
    
    封装OpenCV的双目标定功能，支持从头标定或使用已有的单目内参。
    """
    
    def __init__(
        self,
        fix_intrinsic: bool = False,
        same_focal_length: bool = False,
        use_intrinsic_guess: bool = True,
        zero_tangent_dist: bool = False,
        fix_aspect_ratio: bool = False,
        rational_model: bool = False,
        fix_k3: bool = False,
        fix_k4: bool = True,
        fix_k5: bool = True,
        rectify_alpha: float = 0.0
    ):
        """
        初始化标定器
        
        Args:
            fix_intrinsic: 固定内参（需要提供初始内参）
            same_focal_length: 强制左右相机焦距相同
            zero_tangent_dist: 假设切向畸变为零
            fix_aspect_ratio: 固定纵横比
            rational_model: 使用有理畸变模型
            fix_k3: 固定k3为0
            fix_k4: 固定k4为0
            fix_k5: 固定k5为0
            rectify_alpha: 校正时的alpha参数 (0=裁剪, 1=保留全部)
        """
        self._flags = 0
        
        if fix_intrinsic:
            self._flags |= cv2.CALIB_FIX_INTRINSIC
        if same_focal_length:
            self._flags |= cv2.CALIB_SAME_FOCAL_LENGTH
        if zero_tangent_dist:
            self._flags |= cv2.CALIB_ZERO_TANGENT_DIST
        if fix_aspect_ratio:
            self._flags |= cv2.CALIB_FIX_ASPECT_RATIO
        if rational_model:
            self._flags |= cv2.CALIB_RATIONAL_MODEL
        if fix_k3:
            self._flags |= cv2.CALIB_FIX_K3
        if fix_k4:
            self._flags |= cv2.CALIB_FIX_K4
        if fix_k5:
            self._flags |= cv2.CALIB_FIX_K5
        
        self._rectify_alpha = rectify_alpha
        
        self._criteria = (
            cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
            100, 1e-6
        )
    
    def calibrate(
        self,
        object_points: List[np.ndarray],
        image_points_left: List[np.ndarray],
        image_points_right: List[np.ndarray],
        image_size: Tuple[int, int],
        camera_matrix_left: Optional[np.ndarray] = None,
        dist_coeffs_left: Optional[np.ndarray] = None,
        camera_matrix_right: Optional[np.ndarray] = None,
        dist_coeffs_right: Optional[np.ndarray] = None
    ) -> StereoCalibrationResult:
        """
        执行双目标定
        
        Args:
            object_points: 物体坐标点列表
            image_points_left: 左相机图像坐标点列表
            image_points_right: 右相机图像坐标点列表
            image_size: 图像尺寸 (width, height)
            camera_matrix_left: 左相机初始内参（可选）
            dist_coeffs_left: 左相机初始畸变系数（可选）
            camera_matrix_right: 右相机初始内参（可选）
            dist_coeffs_right: 右相机初始畸变系数（可选）
            
        Returns:
            StereoCalibrationResult: 标定结果
        """
        if len(object_points) == 0:
            return StereoCalibrationResult(success=False)
        
        if len(object_points) != len(image_points_left) != len(image_points_right):
            return StereoCalibrationResult(success=False)
        
        try:
            # 执行双目标定
            (rms, M1, d1, M2, d2, R, T, E, F) = cv2.stereoCalibrate(
                object_points,
                image_points_left,
                image_points_right,
                camera_matrix_left,
                dist_coeffs_left,
                camera_matrix_right,
                dist_coeffs_right,
                image_size,
                flags=self._flags,
                criteria=self._criteria
            )
            
            # 执行立体校正
            R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
                M1, d1, M2, d2, image_size, R, T,
                alpha=self._rectify_alpha
            )
            
            return StereoCalibrationResult(
                success=True,
                rms_error=rms,
                camera_matrix_left=M1,
                dist_coeffs_left=d1,
                camera_matrix_right=M2,
                dist_coeffs_right=d2,
                R=R,
                T=T,
                E=E,
                F=F,
                R1=R1,
                R2=R2,
                P1=P1,
                P2=P2,
                Q=Q,
                image_size=image_size,
                roi_left=tuple(roi1),
                roi_right=tuple(roi2)
            )
            
        except cv2.error as e:
            print(f"双目标定失败: {e}")
            return StereoCalibrationResult(success=False)
    
    def calibrate_with_mono_results(
        self,
        object_points: List[np.ndarray],
        image_points_left: List[np.ndarray],
        image_points_right: List[np.ndarray],
        image_size: Tuple[int, int],
        mono_result_left: MonoCalibrationResult,
        mono_result_right: MonoCalibrationResult
    ) -> StereoCalibrationResult:
        """
        使用已有的单目标定结果进行双目标定
        
        Args:
            object_points: 物体坐标点列表
            image_points_left: 左相机图像坐标点列表
            image_points_right: 右相机图像坐标点列表
            image_size: 图像尺寸
            mono_result_left: 左相机单目标定结果
            mono_result_right: 右相机单目标定结果
        """
        # 使用固定内参的标志
        old_flags = self._flags
        self._flags |= cv2.CALIB_FIX_INTRINSIC
        
        result = self.calibrate(
            object_points,
            image_points_left,
            image_points_right,
            image_size,
            mono_result_left.camera_matrix,
            mono_result_left.dist_coeffs,
            mono_result_right.camera_matrix,
            mono_result_right.dist_coeffs
        )
        
        self._flags = old_flags
        return result
    
    def get_rectification_maps(
        self,
        result: StereoCalibrationResult
    ) -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]:
        """
        获取立体校正映射表
        
        Args:
            result: 双目标定结果
            
        Returns:
            Tuple: ((map1_left, map2_left), (map1_right, map2_right))
        """
        if not result.success:
            return (None, None), (None, None)
        
        map1_left, map2_left = cv2.initUndistortRectifyMap(
            result.camera_matrix_left,
            result.dist_coeffs_left,
            result.R1,
            result.P1,
            result.image_size,
            cv2.CV_16SC2
        )
        
        map1_right, map2_right = cv2.initUndistortRectifyMap(
            result.camera_matrix_right,
            result.dist_coeffs_right,
            result.R2,
            result.P2,
            result.image_size,
            cv2.CV_16SC2
        )
        
        return (map1_left, map2_left), (map1_right, map2_right)
    
    def rectify_images(
        self,
        image_left: np.ndarray,
        image_right: np.ndarray,
        result: StereoCalibrationResult,
        maps: Optional[Tuple] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        校正图像对
        
        Args:
            image_left: 左图像
            image_right: 右图像
            result: 双目标定结果
            maps: 预计算的映射表（可选，用于加速）
            
        Returns:
            Tuple: (校正后的左图像, 校正后的右图像)
        """
        if not result.success:
            return image_left, image_right
        
        if maps is None:
            maps = self.get_rectification_maps(result)
        
        (map1_l, map2_l), (map1_r, map2_r) = maps
        
        rectified_left = cv2.remap(
            image_left, map1_l, map2_l, cv2.INTER_LINEAR
        )
        rectified_right = cv2.remap(
            image_right, map1_r, map2_r, cv2.INTER_LINEAR
        )
        
        return rectified_left, rectified_right
    
    @staticmethod
    def draw_epipolar_lines(
        image_left: np.ndarray,
        image_right: np.ndarray,
        line_spacing: int = 30,
        line_color: Tuple[int, int, int] = (0, 255, 0),
        line_thickness: int = 1
    ) -> np.ndarray:
        """
        在校正后的图像对上绘制极线
        
        用于验证校正效果：如果校正成功，对应点应该在同一水平线上。
        
        Args:
            image_left: 左图像
            image_right: 右图像
            line_spacing: 极线间隔（像素）
            line_color: 极线颜色 (BGR)
            line_thickness: 极线粗细
            
        Returns:
            拼接后的图像，带有水平极线
        """
        combined = np.hstack((image_left, image_right))
        
        for y in range(0, combined.shape[0], line_spacing):
            cv2.line(
                combined,
                (0, y),
                (combined.shape[1], y),
                line_color,
                line_thickness
            )
        
        return combined
    
    @staticmethod
    def compute_disparity(
        rectified_left: np.ndarray,
        rectified_right: np.ndarray,
        num_disparities: int = 128,
        block_size: int = 15
    ) -> np.ndarray:
        """
        计算视差图
        
        Args:
            rectified_left: 校正后的左图像
            rectified_right: 校正后的右图像
            num_disparities: 视差范围
            block_size: 块大小
            
        Returns:
            视差图
        """
        # 转换为灰度
        if len(rectified_left.shape) == 3:
            gray_left = cv2.cvtColor(rectified_left, cv2.COLOR_BGR2GRAY)
        else:
            gray_left = rectified_left
        
        if len(rectified_right.shape) == 3:
            gray_right = cv2.cvtColor(rectified_right, cv2.COLOR_BGR2GRAY)
        else:
            gray_right = rectified_right
        
        # 创建SGBM匹配器
        stereo = cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=num_disparities,
            blockSize=block_size,
            P1=8 * 3 * block_size ** 2,
            P2=32 * 3 * block_size ** 2,
            disp12MaxDiff=1,
            uniquenessRatio=10,
            speckleWindowSize=100,
            speckleRange=32
        )
        
        disparity = stereo.compute(gray_left, gray_right)
        
        return disparity
    
    @staticmethod
    def disparity_to_depth(
        disparity: np.ndarray,
        Q: np.ndarray
    ) -> np.ndarray:
        """
        将视差图转换为深度图
        
        Args:
            disparity: 视差图
            Q: 视差到深度映射矩阵
            
        Returns:
            深度图 (单位与标定时的单位相同，通常为mm)
        """
        points_3d = cv2.reprojectImageTo3D(disparity, Q)
        depth = points_3d[:, :, 2]
        
        return depth
