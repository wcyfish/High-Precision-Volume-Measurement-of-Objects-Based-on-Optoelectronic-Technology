# astra_vol — 基于 Orbbec Astra Pro 深度的体积测量

用 Orbbec **Astra Pro** 结构光相机做 2026 年深圳大学物光创新赛「基于光电技术的物体体积高精度测量」：
对 **L 形块 / 带通孔圆柱 / 矩形盲槽块** 做非接触测量，自动给出尺寸与体积（cm³）。

## 一、先说合规性（重要）

赛题第 2 页明确写着：

> 不得使用相机内置功能、配套软件或厂商 SDK 直接输出的深度图、点云、三维模型、尺寸或体积结果进行测量。

本目录的实现**直接使用 Astra Pro 的深度图**，因此它属于**技术验证/基线原型**，可以直接跑通整条
「深度 → 尺寸 → 体积」链路、把算法和误差分析做扎实；但按赛题原文，**不能作为正式比赛的最终方案**。

它的价值在于：

1. 尺寸/体积算法与相机无关，换成自建结构光或双目（本仓库 `work/meas/` 里的双目方案）后，
   这段 `shape_measure.py` 可以原样复用——这是本项目真正要沉淀的部分；
2. 有一个能立刻跑起来的参照，用来量化「深度精度 1–2 mm 时，体积能到几个百分点」，
   从而判断自建方案需要多高的精度。

正式提交前请与主办方确认口径；若必须完全自建，则把 `astra_capture.py` 换成自建的
「相机 + 激光/结构光」采集，其余代码不变。

## 二、硬件与软件

| 项目 | 要求 |
| --- | --- |
| 深度相机 | Orbbec Astra Pro（本机 VID:PID `2BC5:0403` 深度/音频 + `2BC5:0501` UVC 彩色） |
| 驱动 | OpenNI2 设备驱动 4.3.0.22（设备管理器里 `ORBBEC Depth Sensor` 正常，服务 `obdrv4`） |
| SDK | [orbbec/OpenNI_SDK](https://github.com/orbbec/OpenNI_SDK) 的 OpenNI 2.3.0.86 beta6（Windows x64） |
| Python | **3.12**（`primesense` 在 3.14 上会抛 `TypeError: abstract class`） |
| 依赖 | `numpy`、`opencv-python`、`primesense` |

SDK 目录（含 `OpenNI2.dll` 与 `OpenNI2/Drivers/orbbec.dll`）默认取：

```
C:\Users\86189\Desktop\DSH\astra_pro_sdk\OpenNI2\OpenNI_2.3.0.86_202210111950_4c8f5aa4_beta6_windows\Win64-Release\sdk\libs
```

换机器时用 `--sdk` 指定，或设环境变量 `OPENNI2_REDIST`。

`primesense` 只有 sdist，`pip install` 会卡在构建依赖。可靠装法：

```powershell
# 下载 sdist 后解包，把 primesense 目录直接拷进 site-packages
Invoke-WebRequest https://files.pythonhosted.org/packages/90/cf/df3a7714c9c0b9ab98eca90ed5e053527ca339895fbb17f31027efd9379f/primesense-2.2.0.30-5.tar.gz -OutFile primesense.tar.gz
tar -xzf primesense.tar.gz
Copy-Item primesense-2.2.0.30-5\primesense <venv>\Lib\site-packages\ -Recurse
```

## 三、目录结构

```
work/astra_vol/
├─ astra_capture.py      # 采集：Astra Pro 深度图 -> captures/*.npz
├─ measure_volume.py     # 测量：深度图 -> 尺寸 -> 体积（命令行入口）
├─ depth_geometry.py     # 内参、反投影、飞点剔除、桌面平面拟合与桌面坐标系
├─ shape_measure.py      # 目标分割、尺寸估计、体积公式与积分校验
├─ selftest.py           # 合成深度图自检（不需要相机）
└─ tools/fix_laser.ps1   # 深度全 0 时重启 USB 复合设备（需管理员）
```

## 四、快速开始

```powershell
# 0) 用 3.12 的解释器（示例为本机 venv）
$py = "C:\Users\86189\Desktop\DSH\work\meas\venv312\Scripts\python.exe"

# 1) 自检：不开相机也能验证整条链路
cd work\astra_vol
& $py selftest.py

# 2) 采集一张深度图（目标单独放在桌面中央，镜头朝下/斜下）
& $py astra_capture.py --out captures\cap01.npz --ir

# 3) 测量
& $py measure_volume.py --depth captures\cap01.npz --debug out\          # 人看
& $py measure_volume.py --depth captures\cap01.npz --json                # 交裁判/存档
```

`--shape auto|L|cylinder|pocket|box` 可强制指定形状（现场已知目标类型时更稳）。

采集要点：

- 相机离桌面 **0.5–0.8 m**，目标整体在画面中央，尽量让镜头正对目标上表面；
- 别让目标被别的东西挡住（杯子、手、线），桌面要平整、无强反光；
- 目标离桌面边缘 ≥5 cm，避免桌沿的点混进平面拟合；
- 深色/黑色物体吸收红外，精度会掉，赛题用 PLA 打印件一般没问题。

## 五、算法流程

1. **去飞点**：`remove_flying_pixels` 用 3×3 中值比对，剔除深度不连续处的混合像素；
2. **反投影**：标称内参 `fx=fy=570.342`、`cx=319.5`、`cy=239.5`（640×480，1 mm 单位）；
3. **桌面平面**：RANSAC（抽样子集）求法向 → 再用全部点 `refine_plane` 精修偏移，
   得到桌面坐标系 `xy`（桌内）与 `z`（离桌高度，mm）；
4. **分离目标**：`z > max(6, 5σ)`（σ 由桌面点的 MAD 估计），排除桌面噪声；
5. **上表面**：`z` 的 0.5 mm 直方图取峰值（不是「最高的非空 bin」，后者会偏 +0.9 mm），
   再在峰附近取中值得到高度 `h`；
6. **判形状**：上表面点到形心的半径 CV < 3.5% → 圆柱；否则在**凸包**内找凹陷区
   （用外接矩形会把 1 px 残环也算进去，缺口会和边框连成一片）：凹陷贴外轮廓 → L 形块，
   凹陷在中间 → 盲槽块，无凹陷 → 普通矩形块；
7. **测尺寸**：外廓用 `edge_extrap`（对边缘附近的累计点数拟合直线，外推到 0）。
   原因是深度图是规则像素格，每列点的 x 完全一样，直方图是「梳状」的，
   50% 穿越点会被 0–1 px 的随机相位往里拉 0.2–0.9 mm；而均匀面密度的累计分布是直线，
   其零截距在量化下无偏；
8. **槽深 t**：槽底点的中值相对上表面的高度差；
9. **体积**：按赛题公式

   | 形状 | 公式 |
   | --- | --- |
   | L 形块 | `V = (a·b − u·v)·h` |
   | 带通孔圆柱 | `V = πH/4·(D² − d²)` |
   | 矩形盲槽块 | `V = a·b·h − u·v·t` |

   同时用**高度场积分** `V = Σ zᵢ·(d−zᵢ)²/(fx·fy)` 做一路独立交叉校验（±5%，仅作参考：
   上表面边缘 1 px 环会被去飞点去掉，系统性偏小几个百分点）。

## 六、自检结果（合成深度图，噪声 σ=1.2 mm、1% 丢点）

判据：体积相对误差 < 3% 且每个尺寸误差 ≤ 1.5 mm（≈0.6 m 处 1 个像素，硬件分辨率极限）。

| 目标 | 尺寸误差 | 公式体积 | 相对误差 | 结果 |
| --- | --- | --- | --- | --- |
| L 形块 80×70×60，缺口 30×25 | a +0.45, b +0.63, u +0.25, v +0.40, h 0.00 | 294.80 cm³（真值 291.00） | **1.31%** | PASS |
| 圆柱 D80 / d28 / H70 | D +0.19, d −0.33, H −0.02 | 311.38 cm³（真值 308.76） | **0.85%** | PASS |
| 盲槽块 90×75×55，槽 45×40×20 | a −0.76, b +0.30, u +0.38, v −0.65, t 0.00, h +0.02 | 333.99 cm³（真值 335.25） | **0.37%** | PASS |

结论：在 1.2 mm 深度噪声下，体积误差 <1.5%，远优于赛题「≤5% 满分」的门槛；
剩余 ±0.8 mm 的尺寸误差来自 640×480 / fx≈570 的像素量化，属硬件极限而非算法误差。

## 七、现场使用步骤（8 分钟流程建议）

1. 摆好相机（0.6 m 左右），目标放桌面中央，**先跑一次 `astra_capture.py`**；
2. `measure_volume.py --depth ... --debug out\`，看 `out\top_view.png` 是否正好框住目标
   （覆盖率应 ≈90%）；
3. 现场记录：体积（cm³）、用时、原始数据（`.npz` 留档）；
4. 换目标后重复，不要改程序参数——`--shape auto` 会自动判形状。

## 八、故障排查

**深度全为 0（最常见）**：Astra Pro 的红外散斑激光没亮。判断方法：`astra_capture.py --ir`
看 IR 均值——≈30 是激光熄灭，≈900 是正常。

修复顺序：

1. 跑一次 SDK 自带的 NiViewer（`Win64-Release\tools\NiViewer\NiViewer.exe`），
   左黄右灰、右图有散斑就说明激光已亮，再采集即可；
2. 仍是黑屏 → 管理员运行 `tools\fix_laser.ps1`（对 USB 复合父设备做 Disable/Enable，
   相当于软断电），日志写在 `tools\fix_laser.log`；
3. 还不行 → 物理拔插 USB（直插主板口，别用 Hub）。本机这台 2018 年的样机在多次断电后
   偶尔需要拔插才能恢复，属硬件老化，不是软件问题。

**提示「上表面覆盖率只有 x%」**：画面里不是单个目标（有多余物体/手/线）、目标太小、
或镜头太斜。把目标单独放桌面中央、缩短距离。

**形状判错**：用 `--shape` 强制指定。

**`TypeError: abstract class`（primesense）**：解释器是 3.14，换 3.12。

**进程退出码 `0xC0000374` / `-1073740940`**：`primesense` 卸载 OpenNI2 时的堆损坏，
采集脚本已经用 `os._exit(0)` 规避；自己写脚本时同样处理。

## 九、局限与下一步

- 当前内参为标称值；正式比赛前建议用棋盘格标一次（同 `work/meas/calibrate_stereo.py` 的方法），
  内参误差直接线性影响尺寸；
- 深度图分辨率 640×480、0.6 m 处约 1 mm/像素，尺寸精度已到极限；想再提高需要更高分辨率
  或自建结构光；
- 圆柱的 `d` 对体积最敏感（`d` 差 1 mm → 体积差约 2%），必要时对 `d` 用多帧平均；
- 盲槽块的槽深依赖「槽底可见」，相机太斜时槽底被槽壁遮住，需要正对槽口。