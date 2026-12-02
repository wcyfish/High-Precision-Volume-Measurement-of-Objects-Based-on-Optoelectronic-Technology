"""由深度点云测量 L 形块 / 带通孔圆柱 / 矩形盲槽块的尺寸与体积。

输入是桌面坐标系下的点云 (xy, z)：z 为离桌面高度（mm，向上为正）。
尺寸用“密度阶跃（50% 跨越）”估计边缘，比取分位数极值更抗深度噪声；
体积同时给出公式值（由实测几何参数算）与高度场积分值（独立交叉校验）。
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from depth_geometry import Intrinsics


# ---------------------------------------------------------------- 边缘估计


def _hist(vals: np.ndarray, lo: float, hi: float, bin_w: float, smooth: int = 3):
    n = max(8, int(np.ceil((hi - lo) / bin_w)) + 1)
    edges = lo + np.arange(n + 1) * bin_w
    h, _ = np.histogram(vals, bins=edges)
    k = max(1, int(smooth) | 1)
    hs = np.convolve(h.astype(float), np.ones(k) / k, mode="same")
    return hs, edges


def _crossing(hs, edges, i_in: int, i_out: int, thr: float) -> float:
    """在相邻两个 bin 之间线性插值出阈值位置。"""
    a, b = float(hs[i_in]), float(hs[i_out])
    t = 0.5 if b == a else (thr - a) / (b - a)
    t = min(max(t, 0.0), 1.0)
    lo = min(i_in, i_out)
    return float(edges[lo] + (t if lo == i_in else 1.0 - t) * (edges[1] - edges[0]))


def step_edge(vals: np.ndarray, side: str, frac: float = 0.5,
              bin_w: float = 0.5, win: float = 0.3,
              smooth: int = 5) -> float:
    """估计“一侧无点、另一侧均匀”的边界位置（物理边缘）。

    side='hi' 取高端边界，'lo' 取低端边界。参考电平取靠近边界那一小段
    的局部密度，所以边缘附近密度偏低时（L 形块缺口一侧）也不会偏移。

    bin_w=0.5 mm、smooth=5（约 2.5 mm 窗）是刻意配成“单个深度像素在物体表面
    上的足迹”。步边在对称核平滑后取 50% 跨越是无偏的；窗口太窄时，
    洞口最后一两个稀疏 bin 会把边界系统性往里拉（实测偏差可达 0.5 mm）。
    """
    v = np.asarray(vals, dtype=np.float64)
    if v.size < 30:
        return float(v.max() if side == "hi" else v.min())
    q_lo, q_hi = np.percentile(v, [100 * (1 - win), 100 * win])
    lo, hi = (q_lo, float(v.max())) if side == "hi" else (float(v.min()), q_hi)
    if hi - lo < 4 * bin_w:
        return float(hi if side == "hi" else lo)
    hs, edges = _hist(v, lo, hi, bin_w, smooth)
    m = max(2, len(hs) // 5)
    ref = float(np.median(hs[:m])) if side == "hi" else float(np.median(hs[-m:]))
    if ref <= 0:
        return float(hi if side == "hi" else lo)
    thr = frac * ref
    idx = np.where(hs >= thr)[0]
    if idx.size == 0:
        return float(hi if side == "hi" else lo)
    if side == "hi":
        i = int(idx[-1])
        return float(edges[-1]) if i + 1 >= len(hs) else _crossing(hs, edges, i, i + 1, thr)
    i = int(idx[0])
    return float(edges[0]) if i == 0 else _crossing(hs, edges, i, i - 1, thr)


def edge_extrap(vals: np.ndarray, side: str, span_mm: float = 8.0,
                keep: float = 0.8) -> float:
    """把“边缘附近约 8 mm 区间”内的累计点分布拟合成直线，外推到 0 的位置。

    为什么不用 50% 跨越：深度图是规则像素格，同一个像素列上的点 x 完全相同，
    直方图因此呈“梳齿状”。梳齿最后一个齿到真实边缘的距离是一个随机相位
    （0~1 个像素），50% 跨越会被这个相位系统性往里拉 0.2~0.9 mm。
    而累计分布对均匀面密度是严格直线，像素量化只会让它变成阶梯，
    直线拟合的截距仍然无偏，所以外推法能把这段偏差消掉。

    窗口按“毫米”而不是按比例取：盲槽块的 x 分布中间有一级台阶（槽区面密度
    只有 47%），按 35% 跨度取窗会跨过台阶，把外推结果拉偏 1 mm 以上。
    """
    v = np.sort(np.asarray(vals, dtype=np.float64))
    if v.size < 40:
        return step_edge(v, side)
    lo, hi = float(v[0]), float(v[-1])
    span = hi - lo
    if span < 2.0:
        return lo if side == "lo" else hi

    win = min(span_mm, 0.5 * span)
    for _ in range(3):
        if side == "lo":
            w = v[v <= lo + win]
            c = np.arange(1, w.size + 1) / w.size
        else:
            w = v[v >= hi - win]
            c = np.arange(w.size, 0, -1) / w.size
        if w.size >= 40:
            break
        win *= 1.8
    if w.size < 30 or w[-1] - w[0] < 1.0:
        return step_edge(v, side)

    n = max(10, int(w.size * keep))
    t = w[:n] if side == "lo" else w[w.size - n:]
    cc = c[:n] if side == "lo" else c[w.size - n:]
    # 去掉最外侧那一小段（可能只有半格覆盖），再拟合
    k = max(2, n // 10)
    tt, cc = (t[k:], cc[k:]) if side == "lo" else (t[:n - k], cc[:n - k])
    if tt[-1] - tt[0] < 1.0:
        return step_edge(v, side)
    s, b = np.polyfit(tt, cc, 1)
    if abs(s) < 1e-9:
        return step_edge(v, side)
    e = -b / s
    # 外推结果必须落在“比数据略微靠外”的合理范围内（最多约两个像素）
    slack = max(1.5, 0.02 * span)
    if side == "lo":
        return float(min(max(e, lo - slack), lo + slack))
    return float(min(max(e, hi - slack), hi + slack))


# ---------------------------------------------------------------- 高度与栅格


def top_height(z: np.ndarray, bin_w: float = 0.5) -> float:
    """物体上表面高度：取 z 直方图最高峰（不能用“最高且超过阈值的 bin”，
    否则会落在噪声上尾，系统性偏高约 1 mm）。"""
    v = np.asarray(z, dtype=np.float64)
    lo, hi = float(v.min()), float(v.max())
    if hi - lo < 3 * bin_w:
        return float(np.median(v))
    hs, edges = _hist(v, lo, hi, bin_w)
    i = int(np.argmax(hs))
    z0 = 0.5 * (edges[i] + edges[i + 1])
    sel = np.abs(v - z0) <= 2.0 * bin_w
    if sel.sum() >= 10:
        return float(np.median(v[sel]))
    return float(z0)


def _spacing(xy: np.ndarray) -> float:
    if len(xy) < 10:
        return 1.5
    lo, hi = xy.min(0), xy.max(0)
    area = max(float((hi - lo).prod()), 1e-6)
    return float(np.clip(np.sqrt(area / len(xy)), 0.4, 6.0))


def _raster(xy: np.ndarray, res: float, margin: float = 6.0):
    """把点云栅格化成实心掩膜。

    稀疏点云直接闭运算会因渗流阈值而碎裂，所以内部用 2 倍细分栅格，
    先膨胀（半径约等于点距）连通采样间隙，再少腐蚀一点，最后降采样。
    只在做拓扑判断时用，边界精度由 step_edge 保证。
    """
    sub = 2
    r2 = res / sub
    spacing = _spacing(xy)
    lo = xy.min(0) - margin
    hi = xy.max(0) + margin
    w = max(16, int(np.ceil((hi[0] - lo[0]) / r2)))
    h = max(16, int(np.ceil((hi[1] - lo[1]) / r2)))
    img = np.zeros((h, w), np.uint8)
    ix = np.clip(((xy[:, 0] - lo[0]) / r2).astype(int), 0, w - 1)
    iy = np.clip(((xy[:, 1] - lo[1]) / r2).astype(int), 0, h - 1)
    img[iy, ix] = 255

    # 膨胀半径取约 1.1 倍点距（点多时格子更细，所以按格数换算），
    # 再把半径收回 1 格，兼顾“连成一片”和“洞口不被糊住”。
    kd = max(3, int(round(2.2 * spacing / r2)) | 1)
    ke = max(3, kd - 2)
    img = cv2.dilate(img, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kd, kd)))
    img = cv2.erode(img, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ke, ke)))
    img = cv2.resize(img, (max(8, w // sub), max(8, h // sub)),
                     interpolation=cv2.INTER_AREA)
    return ((img > 110) * 255).astype(np.uint8), lo, res


def _largest_component(mask: np.ndarray) -> np.ndarray:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n <= 1:
        return mask
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return ((lab == i) * 255).astype(np.uint8)


# ---------------------------------------------------------------- 测量结果


@dataclass
class Measurement:
    shape: str
    dims: dict
    volume_formula: float
    volume_integrated: float
    coverage: float
    height: float
    info: dict


def _rect_axes(xy: np.ndarray):
    (cx, cy), (w, h), ang = cv2.minAreaRect(xy.astype(np.float32))
    a = np.deg2rad(ang)
    R = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    return (xy - np.array([cx, cy])) @ R.T, (cx, cy), ang


def _deficit(xy_axis: np.ndarray, res: float):
    """在凸包内找“缺失区域”（L 缺口 / 盲槽），返回 (包围盒, 面积, 外轮廓盒)。

    用凸包而不是外接矩形做参照：L 形块的缺口与盲槽的槽口都会从凸包上“凹”下去，
    取凸包与该掩膜的差集里最大的一块即可。外接矩形边缘 1 像素的残环会让
    缺口和整圈边框连成一片，凸包没有这个问题。
    """
    mask, lo, _ = _raster(xy_axis, res)
    mask = _largest_component(mask)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        raise RuntimeError("点云栅格化后没有轮廓")
    hull = cv2.convexHull(max(cnts, key=cv2.contourArea))
    hmm = np.zeros_like(mask)
    cv2.fillPoly(hmm, [hull], 255)
    empty = cv2.bitwise_and(hmm, cv2.bitwise_not(mask))
    ox, oy, ow, oh = cv2.boundingRect(mask)
    outer = (ox * res + lo[0], (ox + ow) * res + lo[0],
             oy * res + lo[1], (oy + oh) * res + lo[1])
    n, _, stats, _ = cv2.connectedComponentsWithStats(empty, 8)
    if n <= 1:
        return None, 0.0, outer
    areas = stats[1:, cv2.CC_STAT_AREA]
    i = 1 + int(np.argmax(areas))
    bx, by = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP]
    bw, bh = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
    box = (bx * res + lo[0], (bx + bw) * res + lo[0],
           by * res + lo[1], (by + bh) * res + lo[1])
    return box, float(areas.max()) * res * res, outer


def _walls(vals: np.ndarray, mid: float, lo_touch: bool, hi_touch: bool,
           ext_lo: float, ext_hi: float) -> tuple[float, float]:
    """由条带内的点分布求缺失区的两条壁（绝对坐标）。"""
    if lo_touch:                      # 缺口贴在低端：只有一个壁
        return ext_lo, edge_extrap(vals, "lo")
    if hi_touch:                      # 贴在高端
        return edge_extrap(vals, "hi"), ext_hi
    # 中间的空档：分别从两侧向空档逼近
    return (edge_extrap(vals[vals < mid], "hi"),
            edge_extrap(vals[vals > mid], "lo"))


def _measure_like(xy_top, xy_obj, z_obj, shape: str, res: float) -> Measurement:
    p, _, _ = _rect_axes(xy_top)
    x, y = p[:, 0], p[:, 1]
    eL, eR = edge_extrap(x, "lo"), edge_extrap(x, "hi")
    eB, eT = edge_extrap(y, "lo"), edge_extrap(y, "hi")
    a, b = eR - eL, eT - eB
    info = {"edges": (eL, eR, eB, eT), "hole_box": None,
            "at_corner": False, "floor_z": None}

    if shape == "box":
        return Measurement(shape=shape, dims={"a": float(a), "b": float(b)},
                           volume_formula=0.0, volume_integrated=0.0,
                           coverage=0.0, height=0.0, info=info)

    hb, h_area, _ = _deficit(p, res)
    if hb is None or h_area < 25.0:
        raise RuntimeError("未找到缺口或盲槽：请确认形状与摆放（缺口/槽口朝上）")
    ex0, ex1, ey0, ey1 = hb
    tol = max(2.5 * res, 1.5)
    xl, xh = ex0 <= eL + tol, ex1 >= eR - tol
    yl, yh = ey0 <= eB + tol, ey1 >= eT - tol
    strip_x = (y >= ey0 + 1.2 * res) & (y <= ey1 - 1.2 * res)   # 只用洞口内部的条带
    strip_y = (x >= ex0 + 1.2 * res) & (x <= ex1 - 1.2 * res)
    if strip_x.sum() < 30 or strip_y.sum() < 30:                 # 洞太窄时退回整段
        strip_x = (y >= ey0) & (y <= ey1)
        strip_y = (x >= ex0) & (x <= ex1)
    if strip_x.sum() < 30 or strip_y.sum() < 30:
        raise RuntimeError("缺口/槽区域点太少，无法定壁")

    wx0, wx1 = _walls(x[strip_x], 0.5 * (ex0 + ex1), xl, xh, eL, eR)
    wy0, wy1 = _walls(y[strip_y], 0.5 * (ey0 + ey1), yl, yh, eB, eT)
    u, v = max(wx1 - wx0, 0.0), max(wy1 - wy0, 0.0)

    info.update(hole_box=(wx0, wx1, wy0, wy1),
                at_corner=bool((xl or xh) or (yl or yh)))
    if shape == "pocket":
        if xl or xh or yl or yh:
            raise RuntimeError("槽壁贴到外轮廓，不是封闭盲槽")
        # 用与 xy_top 相同的中心/角度变换，保证槽底与槽口对齐
        (cx, cy), _, ang = cv2.minAreaRect(xy_top.astype(np.float32))
        aa = np.deg2rad(ang)
        Rm = np.array([[np.cos(aa), np.sin(aa)], [-np.sin(aa), np.cos(aa)]])
        p_obj = (xy_obj - np.array([cx, cy])) @ Rm.T
        px, py = p_obj[:, 0], p_obj[:, 1]
        d = max(2.0, 1.5 * res)
        sel = (px > wx0 + d) & (px < wx1 - d) & (py > wy0 + d) & (py < wy1 - d)
        if sel.sum() < 30:
            raise RuntimeError("盲槽槽底不可见：请把相机正对槽口")
        info["floor_z"] = float(np.median(z_obj[sel]))

    return Measurement(shape=shape, dims={"a": float(a), "b": float(b),
                                          "u": float(u), "v": float(v)},
                       volume_formula=0.0, volume_integrated=0.0,
                       coverage=0.0, height=0.0, info=info)


def _measure_cylinder(xy_top: np.ndarray, z_top: np.ndarray) -> Measurement:
    c = xy_top.mean(axis=0)
    r = np.linalg.norm(xy_top - c, axis=1)

    # 粗估内孔半径，用于给内壁找窗口
    mask, lo, res = _raster(xy_top, max(0.5, _spacing(xy_top)))
    mask = _largest_component(mask)
    inner_guess = 0.0
    cnts, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hier is not None:
        for k, hh in enumerate(hier[0]):
            if hh[3] == -1:
                continue
            rr = np.linalg.norm((cnts[k].reshape(-1, 2) * res + lo) - c, axis=1)
            if cv2.contourArea(cnts[k]) * res * res > 50:
                inner_guess = max(inner_guess, float(np.percentile(rr, 50)))

    R_out = step_edge(r, "hi", win=0.25)
    R_in = step_edge(r[r < inner_guess + 8.0], "lo", win=0.6) if inner_guess > 3 else 0.0
    return Measurement(shape="cylinder",
                       dims={"D": float(2 * R_out), "d": float(2 * max(R_in, 0.0))},
                       volume_formula=0.0, volume_integrated=0.0,
                       coverage=0.0, height=0.0,
                       info={"center": (float(c[0]), float(c[1])),
                             "R_out": float(R_out), "R_in": float(R_in)})


def _classify(xy_top: np.ndarray) -> str:
    c = xy_top.mean(axis=0)
    r = np.linalg.norm(xy_top - c, axis=1)
    rim = r[r > np.percentile(r, 96) * 0.97]
    if float(np.std(rim) / max(np.mean(rim), 1e-6)) < 0.035:
        return "cylinder"

    res = max(0.5, _spacing(xy_top))
    p, _, _ = _rect_axes(xy_top)
    hb, area, outer = _deficit(p, res)
    if hb is None or area < 25.0:
        return "box"                     # 凸包上没有凹陷：普通矩形块
    tol = max(2.5 * res, 1.5)
    ox0, ox1, oy0, oy1 = outer
    touch = (hb[0] <= ox0 + tol or hb[1] >= ox1 - tol
             or hb[2] <= oy0 + tol or hb[3] >= oy1 - tol)
    return "L" if touch else "pocket"    # 缺口贴边 = L 形块，凹在中间 = 盲槽


def measure(xy: np.ndarray, z: np.ndarray, K: Intrinsics, shape: str = "auto",
            res_scale: float = 1.0) -> Measurement:
    """主入口：xy/z 为桌面坐标系点云，返回尺寸（mm）与体积（mm^3）。"""
    xy = np.asarray(xy, np.float64)
    z = np.asarray(z, np.float64)

    # 先分离目标：桌面自身有 ±1mm 噪声，必须排除
    # 桌面自身有噪声：按实测噪声 5σ 定“离桌面”的阈值（至少 6 mm），
    # 否则零星的桌面抖动点会被当成目标，把高度/积分体积都带偏。
    near = np.abs(z) < 3.0
    sigma = 1.4826 * float(np.median(np.abs(z[near]))) if near.sum() > 1000 else 1.0
    zmin = float(max(6.0, 5.0 * sigma))
    obj = z > zmin
    if obj.sum() < 500:
        raise RuntimeError("桌面上没有检测到目标")
    h = top_height(z[obj])
    top = obj & (np.abs(z - h) <= 2.0)
    if top.sum() < 200:
        raise RuntimeError("上表面点太少：请检查朝向、距离、遮挡")
    xy_obj, z_obj = xy[obj], z[obj]
    xy_top = xy[top]
    res = max(0.4, _spacing(xy_top) * res_scale)

    if shape == "auto":
        shape = _classify(xy_top)

    if shape == "cylinder":
        m = _measure_cylinder(xy_top, z[top])
        D, d = m.dims["D"], m.dims["d"]
        V = np.pi * h / 4.0 * (D ** 2 - d ** 2)
        m.dims["H"] = float(h)
    elif shape == "box":
        m = _measure_like(xy_top, xy_obj, z_obj, shape, res)
        V = m.dims["a"] * m.dims["b"] * h
        m.dims["h"] = float(h)
    elif shape in ("L", "pocket"):
        m = _measure_like(xy_top, xy_obj, z_obj, shape, res)
        a, b, u, v = (m.dims[k] for k in ("a", "b", "u", "v"))
        if m.shape == "L":
            V = (a * b - u * v) * h
        else:
            t = float(h - m.info["floor_z"])
            m.info["floor_z"] = t
            m.dims["t"] = t
            V = a * b * h - u * v * t
        m.dims["h"] = float(h)
    else:
        raise ValueError(f"未知形状 {shape}")

    m.height = float(h)
    m.volume_formula = float(V)
    V_int, dist, _ = integrate_volume(xy, z, K, zmin=zmin)
    m.volume_integrated = float(V_int)
    px_area = dist * dist * K.pixel_solid_angle
    if shape == "cylinder":
        area = np.pi * (m.dims["D"] ** 2 - m.dims["d"] ** 2) / 4.0
    elif shape == "box":
        area = m.dims["a"] * m.dims["b"]
    else:
        area = m.dims["a"] * m.dims["b"] - m.dims["u"] * m.dims["v"]
    # 覆盖率用“上表面所在深度的像素足迹”，不是桌面的足迹
    top_px_area = max(dist - h, 1.0) ** 2 * K.pixel_solid_angle
    m.coverage = float(min(1.5, top.sum() * top_px_area / max(area, 1e-6)))
    if m.coverage < 0.55:
        raise RuntimeError(
            f"上表面覆盖率只有 {m.coverage:.0%}：目标可能太小/太斜/被遮挡，"
            "或画面里不是单个目标（请把目标单独放在桌面中央）")
    if max(m.dims.get("a", 0.0), m.dims.get("b", 0.0), m.dims.get("D", 0.0)) > 400.0:
        raise RuntimeError("量到的外廓超过 400 mm：画面里不止一个物体，或桌面平面拟合错了")
    m.info["camera_dist"] = dist
    m.info["shape"] = shape
    m.dims = {k: float(val) for k, val in m.dims.items()}
    return m


def integrate_volume(xy: np.ndarray, z: np.ndarray, K: Intrinsics,
                     zmin: float = 3.0) -> tuple[float, float, float]:
    """高度场积分体积：与形状公式完全独立的一路交叉校验。

    桌面点到相机的距离用“点间距 × sqrt(fx·fy)”估计（桌面是一张规则像素格），
    所以桌面处单个像素的投影面积 = d²/(fx·fy)，对每个目标点上方的柱体求和。
    返回 (体积 mm³, 桌面距离 mm, 有效像素占比)。
    """
    tab = z <= zmin
    sp = _spacing(xy[tab]) if tab.sum() > 500 else _spacing(xy)
    dist = float(sp * np.sqrt(K.fx * K.fy))
    sel = z > zmin
    if not sel.any():
        return 0.0, dist, 0.0
    # 每个点自身到相机的距离是 dist - z（相机垂直桌面上方 dist），
    # 所以该像素在表面上的足迹 = (dist-z)^2/(fx·fy)，高点处的像素更密。
    dd = np.maximum(dist - z[sel], 0.2 * dist)
    return float(np.sum(z[sel] * dd * dd * K.pixel_solid_angle)), dist, float(sel.mean())