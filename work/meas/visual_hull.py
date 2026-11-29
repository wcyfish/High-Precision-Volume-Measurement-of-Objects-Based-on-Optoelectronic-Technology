# -*- coding: utf-8 -*-
"""双目双剪影的视觉外壳（voxel carving）点云。

用左右两张背光剪影 + 双目/台面标定，把空间体素投到两台相机：
两幅 mask 都判为“物体”的体素保留，得到物体外形的三维点云。

注意：
- 这是**我们自己算的**点云，不是相机 SDK 直接输出的深度图/点云；
  比赛允许自算，但体积仍按“已知形状 + 实测尺寸”的模型算，点云只用于调试/展示。
- 两个视角的视觉外壳是**外包**：能给出大体形状/缺口，但凹槽、孔的内壁
  不一定完整；要更准需要更多视角或激光条纹。
- 剪影必须是背光剪影（物体暗、背景亮）；顶光/棋盘背景会得到侧面薄片。

用法：
  python visual_hull.py --left shots/left/pair_0001.png \
      --right shots/right/pair_0001.png --res 2 --out out/hull.ply --png out/hull.png
"""
import argparse
import os
import sys

import cv2
import numpy as np

from stereo_common import load_npz, make_mask, write_ply

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def _project(P, K, R0=None, t0=None, R=None, T=None):
    """台面点 P(mm) -> 像素。给 R0/t0 先到左相机，再给 R/T 到右相机。"""
    Q = np.asarray(P, dtype=np.float32)
    if R0 is not None:
        Q = (Q @ np.asarray(R0, dtype=np.float32).T
             + np.asarray(t0, dtype=np.float32).reshape(3))
    if R is not None:
        Q = (Q @ np.asarray(R, dtype=np.float32).T
             + np.asarray(T, dtype=np.float32).reshape(3))
    uv = Q @ np.asarray(K, dtype=np.float32).T
    return uv[:, :2] / uv[:, 2:3]


def _inside(mask, uv):
    h, w = mask.shape
    u = np.rint(uv[:, 0]).astype(np.int32)
    v = np.rint(uv[:, 1]).astype(np.int32)
    ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    out = np.zeros(len(uv), bool)
    if ok.any():
        out[ok] = mask[v[ok], u[ok]] > 0
    return out


def carve(m1, m2, st, stage, res=2.0, xmax=120.0, ymax=120.0, zmax=120.0,
          chunk=300000):
    K1, K2 = st["K1"], st["K2"]
    R, T = st["R"], st["T"]
    R0, t0 = stage["R0"], stage["t0"]

    xs = np.arange(-xmax, xmax + 1e-6, res, dtype=np.float32)
    ys = np.arange(-ymax, ymax + 1e-6, res, dtype=np.float32)
    zs = np.arange(0.0, zmax + 1e-6, res, dtype=np.float32)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="xy")
    P = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()]).astype(np.float32)

    keep = np.zeros(len(P), bool)
    for s in range(0, len(P), chunk):
        Q = P[s:s + chunk]
        uv1 = _project(Q, K1, R0=R0, t0=t0)
        uv2 = _project(Q, K2, R0=R0, t0=t0, R=R, T=T)
        keep[s:s + chunk] = _inside(m1, uv1) & _inside(m2, uv2)
    return P[keep], res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--left", required=True)
    ap.add_argument("--right", required=True)
    ap.add_argument("--stereo", default="calib/stereo.npz")
    ap.add_argument("--stage", default="calib/stereo_stage.npz")
    ap.add_argument("--out", default="out/hull.ply")
    ap.add_argument("--png", default="")
    ap.add_argument("--res", type=float, default=2.0, help="体素边长 mm，默认 2")
    ap.add_argument("--xmax", type=float, default=120.0)
    ap.add_argument("--ymax", type=float, default=120.0)
    ap.add_argument("--zmax", type=float, default=120.0)
    ap.add_argument("--thr", type=float, default=0.5)
    args = ap.parse_args()

    st = load_npz(args.stereo)
    stage = load_npz(args.stage)
    a = cv2.imread(args.left, cv2.IMREAD_GRAYSCALE)
    b = cv2.imread(args.right, cv2.IMREAD_GRAYSCALE)
    if a is None or b is None:
        print("读不到图片：", args.left, args.right)
        return 2
    a = cv2.undistort(a, st["K1"], st["D1"])
    b = cv2.undistort(b, st["K2"], st["D2"])
    m1, _ = make_mask(a, thr=args.thr)
    m2, _ = make_mask(b, thr=args.thr)

    pts, res = carve(m1, m2, st, stage, res=args.res, xmax=args.xmax,
                     ymax=args.ymax, zmax=args.zmax)
    if len(pts) == 0:
        print("没有体素被保留：检查剪影（背光/阈值）或标定。")
        return 1
    lo = pts.min(axis=0)
    hi = pts.max(axis=0)
    vol = len(pts) * res ** 3 / 1000.0
    print(f"hull: {len(pts)} voxels @ {res}mm  bbox "
          f"x[{lo[0]:.1f},{hi[0]:.1f}] y[{lo[1]:.1f},{hi[1]:.1f}] "
          f"z[{lo[2]:.1f},{hi[2]:.1f}]  voxel volume={vol:.1f}cm3 (外包，不是测量值)")
    write_ply(args.out, pts, np.full((len(pts), 3), 220, np.uint8))
    print("cloud:", args.out)

    if args.png:
        # 不依赖 matplotlib：上视图 + 前视图，按 z 上色
        p = pts
        W, Hc = 620, 620
        pad = 30
        span_x = 2 * args.xmax
        span_y = 2 * args.ymax
        top = np.zeros((Hc, W, 3), np.uint8)
        front = np.zeros((Hc, W, 3), np.uint8)
        u = ((p[:, 0] + args.xmax) / span_x * (W - 2 * pad) + pad).astype(np.int32)
        v = ((p[:, 1] + args.ymax) / span_y * (Hc - 2 * pad) + pad).astype(np.int32)
        z = p[:, 2]
        zn = (z - z.min()) / max(z.max() - z.min(), 1e-9)
        colors = cv2.applyColorMap((zn * 255).astype(np.uint8).reshape(-1, 1),
                                   cv2.COLORMAP_JET).reshape(-1, 3)
        top[np.clip(v, 0, Hc - 1), np.clip(u, 0, W - 1)] = colors
        vz = ((z.max() - z) / max(z.max() - z.min(), 1e-9) * (Hc - 2 * pad) + pad).astype(np.int32)
        front[np.clip(vz, 0, Hc - 1), np.clip(u, 0, W - 1)] = colors
        for img, title in ((top, "top  x-y"), (front, "front  x-z")):
            cv2.putText(img, title, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 255), 1, cv2.LINE_AA)
        canvas = np.hstack([top, front])
        d = os.path.dirname(args.png)
        if d:
            os.makedirs(d, exist_ok=True)
        cv2.imwrite(args.png, canvas)
        print("png:", args.png)
    return 0


if __name__ == "__main__":
    sys.exit(main())