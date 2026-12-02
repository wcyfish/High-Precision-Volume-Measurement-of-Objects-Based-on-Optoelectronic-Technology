"""用 Orbbec Astra Pro（OpenNI2 + primesense）采集深度图并保存。

用法（必须用 Python 3.12 环境，primesense 在 3.14 上会抛 `TypeError: abstract class`）：

    python astra_capture.py --out captures/cap01.npz
    python astra_capture.py --out captures/cap01.npz --frames 60 --ir

输出 .npz 含 depth(uint16, mm, 480x640)；加 --ir 时另存 ir(uint16)。

注意：Astra Pro 的深度依赖红外散斑激光。若 depth 全为 0，先跑一次
`tools\\NiViewer\\NiViewer.exe` 确认 IR 窗口有散斑；仍为黑屏则对设备做一次
PnP 断电重连（见 README 的“深度全 0”一节），不必反复插拔 USB。
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

# 默认 SDK 位置（可用 --sdk 覆盖）：含 OpenNI2.dll 与 OpenNI2/Drivers 的目录
DEFAULT_SDK = os.environ.get(
    "OPENNI2_REDIST",
    r"C:\Users\86189\Desktop\DSH\astra_pro_sdk\OpenNI2"
    r"\OpenNI_2.3.0.86_202210111950_4c8f5aa4_beta6_windows\Win64-Release\sdk\libs",
)
WIDTH, HEIGHT, FPS = 640, 480, 30


def open_depth_stream(sdk_dir: str, width: int = WIDTH, height: int = HEIGHT):
    from primesense import openni2

    openni2.initialize(sdk_dir)
    dev = openni2.Device.open_any()
    stream = dev.create_depth_stream()
    mode = None
    for vm in dev.get_sensor_info(openni2.SENSOR_DEPTH).videoModes:
        if (vm.resolutionX == width and vm.resolutionY == height
                and vm.pixelFormat == openni2.PIXEL_FORMAT_DEPTH_1_MM):
            mode = vm
            break
    if mode is None:
        raise RuntimeError(f"设备不支持 {width}x{height} 的 1mm 深度模式")
    stream.set_video_mode(mode)
    stream.start()
    return openni2, dev, stream


def grab(stream, width: int, height: int) -> np.ndarray:
    frame = stream.read_frame()
    buf = frame.get_buffer_as_uint16()
    return np.frombuffer(bytes(buf), dtype=np.uint16).reshape(height, width).copy()


def main() -> int:
    ap = argparse.ArgumentParser(description="Astra Pro 深度采集")
    ap.add_argument("--out", default="captures/cap.npz", help="输出 .npz 路径")
    ap.add_argument("--frames", type=int, default=40, help="取多少帧做中值")
    ap.add_argument("--warmup", type=int, default=15, help="预热丢弃帧数")
    ap.add_argument("--sdk", default=DEFAULT_SDK, help="含 OpenNI2.dll 的目录")
    ap.add_argument("--ir", action="store_true", help="同时保存红外图（会停一次深度流）")
    args = ap.parse_args()

    if not os.path.isdir(args.sdk):
        print(f"[!] SDK 目录不存在: {args.sdk}\n    用 --sdk 指定 Win64-Release\\sdk\\libs", file=sys.stderr)
        return 2

    openni2, dev, stream = open_depth_stream(args.sdk)
    info = dev.get_device_info()
    print(f"设备: {info.name.decode(errors='replace')}  uri={info.uri.decode(errors='replace')}")

    for _ in range(max(0, args.warmup)):
        grab(stream, WIDTH, HEIGHT)

    stack = []
    for _ in range(max(1, args.frames)):
        stack.append(grab(stream, WIDTH, HEIGHT))
    depth = np.median(np.stack(stack), axis=0).astype(np.uint16)

    print(f"帧数 {len(stack)}  非零占比 {np.count_nonzero(depth) / depth.size:.1%}  "
          f"范围 {depth[depth > 0].min() if depth.any() else 0}–{depth.max()} mm")

    ir = None
    if args.ir:
        stream.stop()
        try:
            ir_stream = dev.create_ir_stream()
            ir_stream.set_video_mode(openni2.VideoMode(
                pixelFormat=openni2.PIXEL_FORMAT_GRAY16,
                resolutionX=WIDTH, resolutionY=HEIGHT, fps=FPS))
            ir_stream.start()
            for _ in range(5):
                f = ir_stream.read_frame()
            ir = np.frombuffer(bytes(f.get_buffer_as_uint16()),
                               dtype=np.uint16).reshape(HEIGHT, WIDTH).copy()
            ir_stream.stop()
        finally:
            stream.start()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    payload = {"depth": depth}
    if ir is not None:
        payload["ir"] = ir
    np.savez_compressed(args.out, **payload)
    print(f"已保存 {args.out}")

    if depth.max() == 0:
        print("[!] 深度全为 0：红外散斑激光没亮。见 README「深度全 0 的排查」。", file=sys.stderr)

    stream.stop()
    # primesense 在解释器卸载 OpenNI2 时常见 0xC0000374 堆损坏，直接退出最稳
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0 if depth.max() > 0 else 1)


if __name__ == "__main__":
    sys.exit(main())