"""深度图几何：内参、反投影、飞点剔除、桌面平面拟合与桌面坐标系。

坐标系约定
----------
相机坐标系：Z 朝前（光轴），X 朝右，Y 朝下，单位 mm（OpenNI 约定）。
桌面坐标系：z 轴为桌面法向朝上（指向相机），z=0 为桌面，x/y 为桌面内任意正交基。
所有尺寸计算都在桌面坐标系内完成。
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import cv2
import numpy as np


@dataclass
class Intrinsics:
    """针孔内参。默认值为 Astra Pro 深度图 640x480 的标称值。"""

    fx: float = 570.3422241210938
    fy: float = 570.3422241210938
    cx: float = 319.5
    cy: float = 239.5
    width: int = 640
    height: int = 480

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Intrinsics":
        keys = {f: d[f] for f in cls.__dataclass_fields__ if f in d}
        return cls(**keys)

    @property
    def pixel_solid_angle(self) -> float:
        """单个像素在距离 z 处的面积 = z^2 / (fx*fy)。"""
        return 1.0 / (self.fx * self.fy)


def remove_flying_pixels(depth_mm: np.ndarray, tol: float = 6.0) -> np.ndarray:
    """去掉深度不连续处的“飞点”（与 3x3 中值偏离过大的像素）。"""
    d = np.asarray(depth_mm)
    med = cv2.medianBlur(d, 3).astype(np.float32)
    z = d.astype(np.float32)
    bad = (d > 0) & (np.abs(z - med) > tol)
    out = d.copy()
    out[bad] = 0
    return out


def deproject(depth_mm: np.ndarray, K: Intrinsics) -> tuple[np.ndarray, np.ndarray]:
    """uint16 深度图 -> 相机坐标系点云 (N,3) 及其有效掩膜。"""
    d = np.asarray(depth_mm)
    h, w = d.shape
    v, u = np.mgrid[0:h, 0:w]
    valid = d > 0
    z = d[valid].astype(np.float32)
    x = (u[valid].astype(np.float32) - K.cx) * z / K.fx
    y = (v[valid].astype(np.float32) - K.cy) * z / K.fy
    return np.stack([x, y, z], axis=1), valid


def fit_plane_ransac(
    pts: np.ndarray, thresh: float = 2.0, iters: int = 400, seed: int = 0
) -> tuple[np.ndarray, float, np.ndarray]:
    """RANSAC 拟合平面 n·p + d = 0，返回单位法向、偏移和 inlier 掩膜。

    法向取向：使相机原点位于正半空间（即 d > 0），于是 z = n·p + d 就是
    点到桌面的高度（mm，向上为正）。
    """
    rng = np.random.default_rng(seed)
    n = len(pts)
    if n < 10:
        raise ValueError("点云太少，无法拟合桌面")
    best_inl = None
    for _ in range(iters):
        idx = rng.choice(n, 3, replace=False)
        p = pts[idx]
        nrm = np.cross(p[1] - p[0], p[2] - p[0])
        ln = float(np.linalg.norm(nrm))
        if ln < 1e-6:
            continue
        nrm = nrm / ln
        d = -float(nrm @ p[0])
        inl = np.abs(pts @ nrm + d) < thresh
        if best_inl is None or inl.sum() > best_inl.sum():
            best_inl = inl
    if best_inl is None or best_inl.sum() < 10:
        raise RuntimeError("桌面平面拟合失败")

    P = pts[best_inl]
    c = P.mean(axis=0)
    _, _, vt = np.linalg.svd(P - c, full_matrices=False)
    nrm = vt[-1]
    nrm = nrm / np.linalg.norm(nrm)
    d = -float(nrm @ c)

    # 让相机原点在平面上方：z(0) = d > 0
    if d < 0:
        nrm, d = -nrm, -d
    # 用 inlier 高度中位数把平面精确对齐到 0
    h = pts[best_inl] @ nrm + d
    d = d - float(np.median(h))
    inl = np.abs(pts @ nrm + d) < thresh
    return nrm, float(d), inl


def refine_plane(pts: np.ndarray, normal: np.ndarray, d: float,
                 thresh: float = 2.0, iters: int = 4) -> tuple[np.ndarray, float]:
    """用全部点迭代精修平面（RANSAC 只跑了抽样子集，初值可能有倾斜/亚毫米偏差）。

    返回 (单位法向, d)，满足 z = n·p + d，桌面点 z≈0。

    每一轮：用 ±thresh 的对称内点带重算法向（SVD）与偏移（内点均值），再以新平面
    重新选带。必须迭代——RANSAC 初值只要倾斜 0.001 rad，单次拟合剩下的带就不再
    居中，同一次采集在“全点 RANSAC”与“抽样子集 RANSAC”两条路径上会差 1 mm
    （实测 h=56.01 vs 55.01，真值 55.00）。迭代到带居中后结果与初值无关。

    偏移用内点**均值**而不是直方图众数：深度图是 1 mm 量化，桌面点的直方图是
    梳齿状，众数会落到任意一根齿上（差 1 mm）；±thresh 的带是对称的，均值无偏。
    """
    n = np.asarray(normal, np.float64)
    n = n / max(float(np.linalg.norm(n)), 1e-12)
    dd = float(d)
    for _ in range(max(1, iters)):
        inl = np.abs(pts @ n + dd) < thresh
        if inl.sum() < 1000:
            break
        P = pts[inl]
        c = P.mean(axis=0)
        _, _, vt = np.linalg.svd(P - c, full_matrices=False)
        n2 = vt[-1] / max(float(np.linalg.norm(vt[-1])), 1e-12)
        if float(n2 @ n) < 0:      # 保持与上一轮同向（指向上方）
            n2 = -n2
        n = n2
        dd = -float(np.mean(P @ n))
    return n, dd


def table_frame(normal: np.ndarray) -> np.ndarray:
    """构造桌面坐标系旋转矩阵 R（行向量 = e1,e2,up）。"""
    up = normal / np.linalg.norm(normal)
    ref = np.array([1.0, 0.0, 0.0])
    if abs(float(up @ ref)) > 0.9:
        ref = np.array([0.0, 1.0, 0.0])
    e1 = np.cross(ref, up)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    return np.stack([e1, e2, up])


def to_table(pts: np.ndarray, R: np.ndarray, d: float) -> tuple[np.ndarray, np.ndarray]:
    """相机坐标系点云 -> 桌面坐标系 (xy, z)。"""
    xy = pts @ R[:2].T
    z = pts @ R[2] + d
    return xy, z


def pixel_area_factor(K: Intrinsics) -> float:
    """对距离 z 的像素，面积 = z^2 * factor。"""
    return 1.0 / (K.fx * K.fy)