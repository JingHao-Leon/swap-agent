"""
scene_detector.py
自研场景检测器 —— 不依赖 TransNetV2 / PySceneDetect。
算法：相邻帧差 (帧间像素差 + HSV 直方图距离) + 自适应阈值 + 最小长度过滤。
"""
import os
import subprocess
import json
from pathlib import Path
from typing import List, Tuple
import numpy as np


def get_video_info(path: str) -> Tuple[float, float, int]:
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=avg_frame_rate,nb_read_frames,duration",
        "-of", "json", str(path)
    ], text=True)
    info = json.loads(out)["streams"][0]
    fps_str = info.get("avg_frame_rate", "30/1")
    num, den = map(float, fps_str.split("/"))
    fps = num / den if den else 30.0
    total_frames = int(float(info.get("nb_read_frames", 0)))
    duration = float(info.get("duration", total_frames / fps))
    return duration, fps, total_frames


def extract_frames_rgb(video_path: str, sample_fps: float = 10.0) -> Tuple[np.ndarray, float]:
    """
    从视频里按 sample_fps 抽帧，返回 RGB 数组 [N, H, W, 3] (uint8) 和真实 fps。
    用 ffmpeg 输出 rawvideo + RGB，效率比 OpenCV 逐帧读高。
    """
    import cv2
    duration, fps, total = get_video_info(video_path)
    H, W = 0, 0
    # 拿到实际宽高
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height",
        "-of", "json", str(video_path)
    ], text=True)
    info = json.loads(out)["streams"][0]
    W, H = int(info["width"]), int(info["height"])

    # 抽帧
    cmd = [
        "ffmpeg", "-i", str(video_path),
        "-vf", f"fps={sample_fps}",
        "-pix_fmt", "rgb24",
        "-f", "rawvideo", "-"
    ]
    raw = subprocess.check_output(cmd)
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(-1, H, W, 3)
    return frames, sample_fps


def frame_diff_score(frames: np.ndarray) -> np.ndarray:
    """
    计算相邻帧之间的"差异分数"。返回数组 [N-1]。
    分数 = 像素差均值 + HSV 直方图距离。
    """
    import cv2
    N = len(frames)
    if N < 2:
        return np.zeros(0)

    # 转灰度算像素差
    grays = np.array([cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames])
    pixel_diff = np.abs(np.diff(grays.astype(np.int16), axis=0)).mean(axis=(1, 2))
    # 归一化到 0-100
    pixel_diff = pixel_diff / max(pixel_diff.max(), 1e-6) * 100

    # HSV 直方图距离（更鲁棒，对光照/淡入淡出敏感）
    hsvs = np.array([cv2.cvtColor(f, cv2.COLOR_RGB2HSV) for f in frames])
    hsv_scores = np.zeros(N - 1)
    for i in range(N - 1):
        h1 = cv2.calcHist([hsvs[i]], [0, 1], None, [50, 60], [0, 180, 0, 256])
        h2 = cv2.calcHist([hsvs[i+1]], [0, 1], None, [50, 60], [0, 180, 0, 256])
        cv2.normalize(h1, h1)
        cv2.normalize(h2, h2)
        hsv_scores[i] = cv2.compareHist(h1, h2, cv2.HISTCMP_BHATTACHARYYA) * 100

    # 综合：像素差 × 0.5 + 直方图距离 × 0.5
    combined = pixel_diff * 0.5 + hsv_scores * 0.5
    return combined


def find_scene_boundaries(
    video_path: str,
    sample_fps: float = 10.0,
    min_scene_sec: float = 0.3,
    sensitivity: float = 1.0,
) -> List[Tuple[int, int]]:
    """
    主函数：返回 [(start_frame, end_frame), ...] 列表。
    算法：
      1. 抽帧（10fps 够用，比帧级 30fps 快 3x）
      2. 计算相邻帧差
      3. 局部峰 + 启发式阈值（= baseline 3 倍以上 & > sensitivity*3）
      4. 过滤过短段
    """
    duration, fps, total_frames = get_video_info(video_path)
    print(f"  视频: {duration:.2f}s @ {fps:.1f}fps, {total_frames} 帧")

    frames, s_fps = extract_frames_rgb(video_path, sample_fps=sample_fps)
    N = len(frames)
    print(f"  采样: {N} 帧 @ {s_fps:.1f}fps")

    scores = frame_diff_score(frames)
    print(f"  帧差: mean={scores.mean():.2f}, max={scores.max():.2f}, p95={np.percentile(scores, 95):.2f}")

    # 找局部峰（不依赖固定阈值，按局部窗口）
    # 策略：滑动窗口内取 max，若本帧 > window_max * 阈值，标为峰
    # 更简单：找每个"高原"（连续 3+ 帧都高于周围）的中点
    is_peak = np.zeros(N - 1, dtype=bool)
    window = 3  # 左右各看 3 帧
    prominence_factor = 1.2 * sensitivity  # 局部峰要比窗口均值高
    for i in range(window, N - 1 - window):
        left = scores[i-window:i]
        right = scores[i+1:i+window+1]
        neighbors = np.concatenate([left, right])
        local_max = neighbors.max()
        if scores[i] > local_max * prominence_factor and scores[i] > 5.0:
            is_peak[i] = True

    peak_indices = np.where(is_peak)[0]
    print(f"  候选峰: {len(peak_indices)} 个")

    # 后处理：合并相邻峰（差距 < 3 帧的）
    if len(peak_indices) > 1:
        merged = [peak_indices[0]]
        for p in peak_indices[1:]:
            if p - merged[-1] >= 3:
                merged.append(p)
            else:
                # 保留分数更高的
                if scores[p] > scores[merged[-1]]:
                    merged[-1] = p
        peak_indices = np.array(merged)
        print(f"  合并后: {len(peak_indices)} 个")

    # 转回真实帧号
    peak_frames = (peak_indices * fps / s_fps).astype(int)

    # 切分：每个峰是切点
    if len(peak_frames) == 0:
        # 没有任何切点 → 整段一个场景
        return [(0, total_frames - 1)]

    # 在峰处切分
    cut_points = sorted(set([0] + list(peak_frames) + [total_frames - 1]))
    # 过滤过短段
    min_frames = max(int(min_scene_sec * fps), 5)
    scenes = []
    for i in range(len(cut_points) - 1):
        s, e = cut_points[i], cut_points[i+1]
        if e - s + 1 >= min_frames:
            scenes.append((s, e))

    # 合并：如果首尾段太短，并进相邻段
    if len(scenes) >= 2 and scenes[0][1] - scenes[0][0] + 1 < min_frames:
        scenes[1] = (scenes[0][0], scenes[1][1])
        scenes = scenes[1:]
    if len(scenes) >= 2 and scenes[-1][1] - scenes[-1][0] + 1 < min_frames:
        scenes[-2] = (scenes[-2][0], scenes[-1][1])
        scenes = scenes[:-1]

    return scenes


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python3 scene_detector.py <video> [min_scene_sec] [sensitivity]")
        sys.exit(1)
    video = sys.argv[1]
    min_sec = float(sys.argv[2]) if len(sys.argv) > 2 else 0.3
    sens = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
    scenes = find_scene_boundaries(video, min_scene_sec=min_sec, sensitivity=sens)
    print(f"\n检测到 {len(scenes)} 个场景:")
    for i, (s, e) in enumerate(scenes, 1):
        dur, fps, _ = get_video_info(video)
        print(f"  {i:02d}: 帧 {s:4d}-{e:4d}  ({s/fps:.2f}s → {e/fps:.2f}s,  {(e-s+1)/fps:.2f}s)")
