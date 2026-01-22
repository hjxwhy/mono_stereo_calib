"""
单目相机标定模块
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass, field
import yaml
import json
from pathlib import Path


@dataclass
class MonoCalibrationResult:
    """单目标定结果"""
    success: bool
    rms_error: float = 0.0
    camera_matrix: Optional[np.ndarray] = None  # 3x3 内参矩阵
    dist_coeffs: Optional[np.ndarray] = None  # 畸变系数
    rvecs: Optional[List[np.ndarray]] = None  # 旋转向量列表
    tvecs: Optional[List[np.ndarray]] = None  # 平移向量列表
    image_size: Tuple[int, int] = (0, 0)
    
    # 可选的详细信息
    per_view_errors: Optional[np.ndarray] = None  # 每张图的重投影误差
    
    @property
    def fx(self) -> float:
        """X方向焦距"""
        if self.camera_matrix is not None:
            return float(self.camera_matrix[0, 0])
        return 0.0
    
    @property
    def fy(self) -> float:
        """Y方向焦距"""
        if self.camera_matrix is not None:
            return float(self.camera_matrix[1, 1])
        return 0.0
    
    @property
    def cx(self) -> float:
        """主点X坐标"""
        if self.camera_matrix is not None:
            return float(self.camera_matrix[0, 2])
        return 0.0
    
    @property
    def cy(self) -> float:
        """主点Y坐标"""
        if self.camera_matrix is not None:
            return float(self.camera_matrix[1, 2])
        return 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        result = {
            'success': self.success,
            'rms_error': self.rms_error,
            'image_size': list(self.image_size),
        }
        
        if self.camera_matrix is not None:
            result['camera_matrix'] = self.camera_matrix.tolist()
            result['fx'] = self.fx
            result['fy'] = self.fy
            result['cx'] = self.cx
            result['cy'] = self.cy
        
        if self.dist_coeffs is not None:
            result['dist_coeffs'] = self.dist_coeffs.flatten().tolist()
        
        if self.per_view_errors is not None:
            result['per_view_errors'] = self.per_view_errors.tolist()
        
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
            # OpenCV FileStorage格式
            fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_WRITE)
            fs.write('image_width', self.image_size[0])
            fs.write('image_height', self.image_size[1])
            fs.write('camera_matrix', self.camera_matrix)
            fs.write('distortion_coefficients', self.dist_coeffs)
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
    def load(cls, filepath: str) -> 'MonoCalibrationResult':
        """从文件加载标定结果"""
        path = Path(filepath)
        
        if path.suffix in ['.yaml', '.yml']:
            # 尝试作为OpenCV FileStorage读取
            fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
            if not fs.isOpened():
                # 作为普通YAML读取
                with open(path, 'r') as f:
                    data = yaml.safe_load(f)
                
                return cls(
                    success=data.get('success', True),
                    rms_error=data.get('rms_error', 0.0),
                    camera_matrix=np.array(data['camera_matrix']) if 'camera_matrix' in data else None,
                    dist_coeffs=np.array(data['dist_coeffs']) if 'dist_coeffs' in data else None,
                    image_size=tuple(data.get('image_size', (0, 0)))
                )
            else:
                camera_matrix = fs.getNode('camera_matrix').mat()
                dist_coeffs = fs.getNode('distortion_coefficients').mat()
                width = int(fs.getNode('image_width').real())
                height = int(fs.getNode('image_height').real())
                rms = fs.getNode('rms_error').real()
                fs.release()
                
                return cls(
                    success=True,
                    rms_error=rms,
                    camera_matrix=camera_matrix,
                    dist_coeffs=dist_coeffs,
                    image_size=(width, height)
                )
        
        elif path.suffix == '.json':
            with open(path, 'r') as f:
                data = json.load(f)
            
            return cls(
                success=data.get('success', True),
                rms_error=data.get('rms_error', 0.0),
                camera_matrix=np.array(data['camera_matrix']) if 'camera_matrix' in data else None,
                dist_coeffs=np.array(data['dist_coeffs']) if 'dist_coeffs' in data else None,
                image_size=tuple(data.get('image_size', (0, 0)))
            )
        
        else:
            raise ValueError(f"不支持的文件格式: {path.suffix}")


class MonoCalibrator:
    """
    单目相机标定器
    
    封装OpenCV的相机标定功能，提供便捷的接口。
    """
    
    def __init__(
        self,
        fix_aspect_ratio: bool = False,
        zero_tangent_dist: bool = False,
        fix_principal_point: bool = False,
        rational_model: bool = False,
        fix_k3: bool = False,
        fix_k4: bool = True,
        fix_k5: bool = True,
        fix_k6: bool = True
    ):
        """
        初始化标定器
        
        Args:
            fix_aspect_ratio: 固定纵横比 (fx = fy)
            zero_tangent_dist: 假设切向畸变为零
            fix_principal_point: 固定主点在图像中心
            rational_model: 使用有理模型 (k4, k5, k6)
            fix_k3: 固定k3为0
            fix_k4: 固定k4为0
            fix_k5: 固定k5为0
            fix_k6: 固定k6为0
        """
        self._flags = 0
        
        if fix_aspect_ratio:
            self._flags |= cv2.CALIB_FIX_ASPECT_RATIO
        if zero_tangent_dist:
            self._flags |= cv2.CALIB_ZERO_TANGENT_DIST
        if fix_principal_point:
            self._flags |= cv2.CALIB_FIX_PRINCIPAL_POINT
        if rational_model:
            self._flags |= cv2.CALIB_RATIONAL_MODEL
        if fix_k3:
            self._flags |= cv2.CALIB_FIX_K3
        if fix_k4:
            self._flags |= cv2.CALIB_FIX_K4
        if fix_k5:
            self._flags |= cv2.CALIB_FIX_K5
        if fix_k6:
            self._flags |= cv2.CALIB_FIX_K6
        
        self._criteria = (
            cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
            100, 1e-6
        )
    
    def calibrate(
        self,
        object_points: List[np.ndarray],
        image_points: List[np.ndarray],
        image_size: Tuple[int, int],
        initial_camera_matrix: Optional[np.ndarray] = None,
        initial_dist_coeffs: Optional[np.ndarray] = None
    ) -> MonoCalibrationResult:
        """
        执行单目标定
        
        Args:
            object_points: 物体坐标点列表
            image_points: 图像坐标点列表
            image_size: 图像尺寸 (width, height)
            initial_camera_matrix: 初始内参矩阵（可选）
            initial_dist_coeffs: 初始畸变系数（可选）
            
        Returns:
            MonoCalibrationResult: 标定结果
        """
        if len(object_points) == 0 or len(image_points) == 0:
            return MonoCalibrationResult(success=False)
        
        if len(object_points) != len(image_points):
            return MonoCalibrationResult(success=False)
        
        try:
            # 设置初始值
            flags = self._flags
            if initial_camera_matrix is not None:
                flags |= cv2.CALIB_USE_INTRINSIC_GUESS
            
            # 执行标定
            rms, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
                object_points,
                image_points,
                image_size,
                initial_camera_matrix,
                initial_dist_coeffs,
                flags=flags,
                criteria=self._criteria
            )
            
            # 计算每张图的重投影误差
            per_view_errors = self._compute_per_view_errors(
                object_points, image_points,
                camera_matrix, dist_coeffs, rvecs, tvecs
            )
            
            return MonoCalibrationResult(
                success=True,
                rms_error=rms,
                camera_matrix=camera_matrix,
                dist_coeffs=dist_coeffs,
                rvecs=rvecs,
                tvecs=tvecs,
                image_size=image_size,
                per_view_errors=per_view_errors
            )
            
        except cv2.error as e:
            print(f"标定失败: {e}")
            return MonoCalibrationResult(success=False)
    
    def _compute_per_view_errors(
        self,
        object_points: List[np.ndarray],
        image_points: List[np.ndarray],
        camera_matrix: np.ndarray,
        dist_coeffs: np.ndarray,
        rvecs: List[np.ndarray],
        tvecs: List[np.ndarray]
    ) -> np.ndarray:
        """计算每张图的重投影误差"""
        errors = []
        
        for i in range(len(object_points)):
            projected, _ = cv2.projectPoints(
                object_points[i], rvecs[i], tvecs[i],
                camera_matrix, dist_coeffs
            )
            
            error = cv2.norm(
                image_points[i], projected, cv2.NORM_L2
            ) / len(projected)
            errors.append(error)
        
        return np.array(errors)
    
    def undistort_image(
        self,
        image: np.ndarray,
        result: MonoCalibrationResult,
        new_camera_matrix: Optional[np.ndarray] = None,
        alpha: float = 0.0
    ) -> np.ndarray:
        """
        去畸变图像
        
        Args:
            image: 输入图像
            result: 标定结果
            new_camera_matrix: 新的内参矩阵（可选）
            alpha: 0=裁剪黑边, 1=保留所有像素
            
        Returns:
            去畸变后的图像
        """
        if not result.success or result.camera_matrix is None:
            return image
        
        if new_camera_matrix is None:
            new_camera_matrix, roi = cv2.getOptimalNewCameraMatrix(
                result.camera_matrix, result.dist_coeffs,
                result.image_size, alpha
            )
        
        undistorted = cv2.undistort(
            image, result.camera_matrix, result.dist_coeffs,
            None, new_camera_matrix
        )
        
        return undistorted
    
    def get_undistort_maps(
        self,
        result: MonoCalibrationResult,
        alpha: float = 0.0
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        获取去畸变映射表
        
        Args:
            result: 标定结果
            alpha: 0=裁剪黑边, 1=保留所有像素
            
        Returns:
            Tuple: (map1, map2, new_camera_matrix)
        """
        if not result.success or result.camera_matrix is None:
            return None, None, None
        
        new_camera_matrix, roi = cv2.getOptimalNewCameraMatrix(
            result.camera_matrix, result.dist_coeffs,
            result.image_size, alpha
        )
        
        map1, map2 = cv2.initUndistortRectifyMap(
            result.camera_matrix, result.dist_coeffs,
            None, new_camera_matrix,
            result.image_size, cv2.CV_16SC2
        )
        
        return map1, map2, new_camera_matrix
    
    @staticmethod
    def compute_reprojection_error(
        object_points: np.ndarray,
        image_points: np.ndarray,
        camera_matrix: np.ndarray,
        dist_coeffs: np.ndarray,
        rvec: np.ndarray,
        tvec: np.ndarray
    ) -> float:
        """计算单帧的重投影误差"""
        projected, _ = cv2.projectPoints(
            object_points, rvec, tvec,
            camera_matrix, dist_coeffs
        )
        
        return cv2.norm(image_points, projected, cv2.NORM_L2) / len(projected)
