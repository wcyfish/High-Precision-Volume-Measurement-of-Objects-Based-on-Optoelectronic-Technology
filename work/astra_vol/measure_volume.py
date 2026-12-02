"""从深度图测量赛题目标体积（L 形块 / 带通孔圆柱 / 矩形盲槽块）。

流程：深度图 → 去飞点 → 反投影点云 → RANSAC 拟合桌面 → 桌面坐标系
     → 分离目标 → 测尺寸 → 按赛题公式算体积（并用高度场积分做独立校验）。

    python measure_volume.py --depth captures/cap01.npz
    python measure_volume.py --depth captures/cap01.npz --shape cylinder --debug out/
    python measure_volume.py --depth captures/cap01.npz --shape auto --json

体积公式（赛题第 1 页，缺口/通孔/盲槽不计入）：
    L 形块        V = (a*b - u*v) * h
    带通孔圆柱    V = pi*H/4 * (D^2 - d^2)
    矩形盲槽块    V = a*b*h - u*v*t
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

from depth_geometry import (Intrinsics, deproject, fit_plane_ransac,
                            refine_plane, remove_flying_pixels, table_frame,
                            to_table)
from shape_measure import measure

SHAPE_LABEL = {"L": "L 形块", "cylinder": "带通孔圆柱",
               "pocket": "矩形盲槽块", "box": "矩形块"}


def load_depth(path: str) -> np.ndarray:
    if path.endswith(".npz"):
        with np.load(path) as z:
            if "depth" not in z:
                raise SystemExit(f"{path} 里没有 depth 数组")
            return z["depth"].astype(np.uint16)
    depth = np.load(path)
    return depth.astype(np.uint16)


def load_intrinsics(path: str | None, shape) -> Intrinsics:
    if not path:
        return Intrinsics()
    with open(path, "r", encoding="utf-8") as f:
        K = Intrinsics.from_dict(json.load(f))
    if (K.width, K.height) != (shape[1], shape[0]):
        raise SystemExit(f"内参与深度图尺寸不符：{K.width}x{K.height} vs {shape[1]}x{shape[0]}")
    return K


def run(depth: np.ndarray, K: Intrinsics, shape: str = "auto"):
    depth = remove_flying_pixels(depth)
    pts, valid = deproject(depth, K)
    if len(pts) < 5000:
        raise SystemExit("有效深度点太少：检查距离（0.6–8 m）、遮挡和红外激光")
    # RANSAC 只用抽样子集找法向，再用全部点精修平面
    sub = pts[:: max(1, len(pts) // 60000)]
    normal, d, _ = fit_plane_ransac(sub)
    normal, d = refine_plane(pts, normal, d)
    R = table_frame(normal)
    xy, z = to_table(pts, R, d)
    m = measure(xy, z, K, shape=shape)
    return m, dict(xy=xy, z=z, normal=normal, dist=d)


def report(m, depth: np.ndarray) -> str:
    lines = [f"形状判定: {SHAPE_LABEL.get(m.shape, m.shape)}",
             f"上表面高度 h = {m.height:.2f} mm",
             "尺寸:"]
    keys = ["a", "b", "u", "v", "h", "D", "d", "H", "t"]
    for k in keys:
        if k in m.dims:
            lines.append(f"  {k} = {m.dims[k]:8.2f} mm")
    lines.append(f"体积(公式) = {m.volume_formula / 1000.0:9.2f} cm3")
    lines.append(f"体积(积分) = {m.volume_integrated / 1000.0:9.2f} cm3"
                 f"   (与公式差 {100 * (m.volume_integrated / max(m.volume_formula, 1) - 1):+.1f}%)")
    lines.append(f"上表面覆盖率 = {100 * m.coverage:.0f}%   相机高度 ≈ {m.info.get('camera_dist', 0):.0f} mm")
    if m.info.get("floor_z") is not None:
        lines.append(f"盲槽槽深 t = {m.info['floor_z']:.2f} mm")
    return "\n".join(lines)


def save_debug(outdir: str, depth: np.ndarray, aux: dict, m) -> list[str]:
    import cv2
    os.makedirs(outdir, exist_ok=True)
    paths = []

    vis = np.zeros(depth.shape + (3,), np.uint8)
    ok = depth > 0
    if ok.any():
        lo, hi = np.percentile(depth[ok], [1, 99])
        vis = cv2.applyColorMap(
            np.clip((depth.astype(np.float32) - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8),
            cv2.COLORMAP_TURBO)
        vis[~ok] = 0
    p = os.path.join(outdir, "depth.png")
    cv2.imwrite(p, vis)
    paths.append(p)

    # 桌面坐标系俯视图：把上表面点画成栅格，便于肉眼核对测量区域
    xy, z = aux["xy"], aux["z"]
    sel = z > 3.0
    if sel.any():
        q = xy[sel]
        lo = q.min(axis=0) - 5
        hi = q.max(axis=0) + 5
        res = max(0.5, float(np.ptp(q[:, 0])) / 700.0)
        W = int((hi[0] - lo[0]) / res) + 1
        H = int((hi[1] - lo[1]) / res) + 1
        img = np.zeros((H, W), np.uint8)
        iu = np.clip(((q[:, 0] - lo[0]) / res).astype(int), 0, W - 1)
        iv = np.clip(((q[:, 1] - lo[1]) / res).astype(int), 0, H - 1)
        img[iv, iu] = 255
        img = cv2.flip(img, 0)
        img = cv2.dilate(img, np.ones((3, 3), np.uint8))
        rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        txt = f"{SHAPE_LABEL.get(m.shape, m.shape)}  V={m.volume_formula / 1000:.1f}cm3"
        cv2.putText(rgb, txt, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
        p = os.path.join(outdir, "top_view.png")
        cv2.imwrite(p, rgb)
        paths.append(p)
    return paths


def main() -> int:
    ap = argparse.ArgumentParser(description="赛题目标体积测量")
    ap.add_argument("--depth", required=True, help="深度图 .npz/.npy 路径")
    ap.add_argument("--shape", default="auto",
                    choices=["auto", "L", "cylinder", "pocket", "box"])
    ap.add_argument("--intrinsics", default=None, help="标定内参 JSON（默认标称值）")
    ap.add_argument("--debug", default=None, help="输出调试图的目录")
    ap.add_argument("--json", action="store_true", help="以 JSON 输出结果")
    args = ap.parse_args()

    depth = load_depth(args.depth)
    K = load_intrinsics(args.intrinsics, depth.shape)
    try:
        m, aux = run(depth, K, args.shape)
    except RuntimeError as exc:
        print(f"[!] {exc}", file=sys.stderr)
        return 1

    if args.debug:
        for p in save_debug(args.debug, depth, aux, m):
            print(f"调试图: {p}")

    if args.json:
        out = {"shape": m.shape, "dims_mm": m.dims, "height_mm": m.height,
               "volume_cm3": round(m.volume_formula / 1000.0, 3),
               "volume_integrated_cm3": round(m.volume_integrated / 1000.0, 3),
               "coverage": round(m.coverage, 3),
               "camera_distance_mm": round(m.info.get("camera_dist", 0.0), 1)}
        print(json.dumps(out, ensure_ascii=False, indent=2))
    else:
        print(report(m, depth))
    return 0


if __name__ == "__main__":
    sys.exit(main())