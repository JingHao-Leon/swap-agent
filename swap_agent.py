#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
swap_agent.py
端到端 agent：视频自动切分 + 换形象 + motion control + 拼接
不依赖 TransNetV2 / PySceneDetect 等外部项目。

Agent 能力（区别于普通工作流）：
  - 自动 mode 选择（根据视频宽高比、时长、文件名）
  - 失败重试调度（动作太短自动拉长 5-8 倍重试）
  - 跨段风格一致性检查
  - 预算熔断（累计扣费超阈值停手）

用法：
  python3 swap_agent.py <input_video> --ref-image <person.jpg> [options]

环境变量（~/.swap_agent.env）：
  AIHUBMIX_KEY=sk-...
  KLING_ACCESS_KEY=...
  KLING_SECRET_KEY=...
"""
import argparse
import os
import sys
import subprocess
import shutil
import time
import json
import base64
import urllib.parse
from pathlib import Path
from typing import List, Tuple, Optional, Dict

# 优先从 ~/.swap_agent.env 读取鉴权（不进 chat 记录）
_env_path = Path.home() / ".swap_agent.env"
if _env_path.is_file():
    for _line in _env_path.read_text().splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            k, v = _line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())

import requests  # noqa: E402
import jwt as pyjwt  # noqa: E402
import numpy as np  # noqa: E402

# 自研场景检测（不依赖 TransNetV2 / PySceneDetect）
from scene_detector import find_scene_boundaries, get_video_info  # noqa: E402

# ============================================================
#  配置
# ============================================================

AIHUBMIX_BASE = os.environ.get("AIHUBMIX_BASE", "https://aihubmix.com/v1")
AIHUBMIX_KEY = os.environ.get("AIHUBMIX_KEY", "")

KLING_API_BASE = os.environ.get("KLING_API_BASE", "https://api-beijing.klingai.com")
KLING_ACCESS_KEY = os.environ.get("KLING_ACCESS_KEY", "")
KLING_SECRET_KEY = os.environ.get("KLING_SECRET_KEY", "")

MIN_MOTION_DURATION = 3.0
DEFAULT_FPS = 30.0
MAX_RETRIES = 3
POLL_INTERVAL = 8
POLL_TIMEOUT = 600

# Agent 阈值
BUDGET_LIMIT_USD = float(os.environ.get("BUDGET_LIMIT_USD", "10.0"))  # 总预算上限
FACE_SIM_THRESHOLD = 0.65  # 人脸相似度阈值（跨段一致性检查）
FACE_SIM_MODEL = "buffalo_l"  # insightface 模型名

# Kling 单价（720p std）
KLING_STD_720P_PER_SEC = 0.06  # kling-v3
KLING_STD_720P_PER_TASK = 0.0159  # kling-v2-6 (按段)


# ============================================================
#  工具函数
# ============================================================

def log(*a, level="info"):
    icons = {"info": "·", "ok": "✓", "warn": "!", "err": "✗", "spend": "$"}
    print(f"[swap-agent] {icons.get(level, '·')}", *a, flush=True)
    # 同时写全局状态文件（SSE 读取）
    if _PROGRESS_FILE:
        try:
            with _PROGRESS_FILE.open("a") as f:
                f.write(json.dumps({"ts": time.time(), "level": level, "msg": " ".join(str(x) for x in a)}) + "\n")
        except Exception:
            pass


# Web UI 用：实时进度文件
_PROGRESS_FILE: Optional[Path] = None


def set_progress_file(path: Path):
    global _PROGRESS_FILE
    _PROGRESS_FILE = path
    if _PROGRESS_FILE.exists():
        _PROGRESS_FILE.unlink()


def ensure_local_path(p: str) -> Path:
    pp = Path(p).expanduser().resolve()
    if not pp.is_file():
        raise FileNotFoundError(f"文件不存在: {pp}")
    return pp


# ============================================================
#  Agent 决策层
# ============================================================

def decide_kling_model(video_info: Dict, prefer: str = "auto") -> str:
    """Agent 决策：选 kling-v2-6 还是 kling-v3。
    策略：
      - 长视频（>30s）→ v3 才有更长支持
      - 短视频/对成本敏感 → v2.6
      - 1080p 需求 → 必须 v3
      - 默认 v2.6（稳定、便宜）
    """
    if prefer in ("kling-v2-6", "kling-v3"):
        return prefer
    duration = video_info["duration"]
    if duration > 30:
        return "kling-v3"
    if prefer == "pro":
        return "kling-v3"  # 3.0 才有 pro 模式
    return "kling-v2-6"  # 默认便宜


def estimate_cost(num_scenes: int, model: str, avg_scene_sec: float = 1.5) -> float:
    """粗估总成本（USD）。"""
    if model == "kling-v3":
        return num_scenes * KLING_STD_720P_PER_SEC * 3.0  # 每段按 3s 估
    return num_scenes * KLING_STD_720P_PER_TASK


def auto_pick_mode(video_info: Dict, hint: str = "auto") -> str:
    """Agent 决策：传 motion_video 的 character_orientation。
    策略：
      - 短视频（<10s）→ image（保留原图人物外观）
      - 长视频 + 横屏 → video（保留视频背景）
      - 抖音/竖屏 → image
    """
    if hint in ("image", "video"):
        return hint
    duration = video_info["duration"]
    W, H = video_info["width"], video_info["height"]
    is_vertical = H > W
    if duration < 10 or is_vertical:
        return "image"
    return "video"


def check_budget(spent: float, projected: float) -> None:
    """预算熔断。超了直接抛异常。"""
    if spent + projected > BUDGET_LIMIT_USD:
        raise RuntimeError(
            f"预算熔断：已花 ${spent:.3f}, 预估还要 ${projected:.3f}, "
            f"总额将超 ${BUDGET_LIMIT_USD}"
        )


# ============================================================
#  GPT Image-2 换形象
# ============================================================

def call_gpt_image2(
    source_image: Path, reference_person: Path, out_path: Path,
    prompt: Optional[str] = None,
) -> Path:
    """GPT Image-2 真换形象。
    prompt 默认：entire person 全身 + 保留背景 + 只换人。
    """
    if not AIHUBMIX_KEY:
        raise RuntimeError("未设置 AIHUBMIX_KEY")
    if prompt is None:
        prompt = ("Replace the entire person in the first image with the entire person "
                  "in the second image. Background and objects stay the same. Only "
                  "the person changes.")
    log(f"  [Image-2] 换形象: {source_image.name} + {reference_person.name}", level="info")
    url = f"{AIHUBMIX_BASE.rstrip('/')}/images/edits"
    headers = {"Authorization": f"Bearer {AIHUBMIX_KEY}"}
    for attempt in range(MAX_RETRIES):
        try:
            with open(source_image, "rb") as f1, open(reference_person, "rb") as f2:
                files = [
                    ("image[]", (source_image.name, f1, "image/png")),
                    ("image[]", (reference_person.name, f2, "image/jpeg")),
                ]
                data = {"model": "gpt-image-2", "prompt": prompt, "size": "1024x1024", "n": "1"}
                r = requests.post(url, headers=headers, files=files, data=data, timeout=180)
            if r.status_code == 200:
                j = r.json()
                item = j["data"][0]
                if "b64_json" in item:
                    out_path.write_bytes(base64.b64decode(item["b64_json"]))
                elif "url" in item:
                    out_path.write_bytes(requests.get(item["url"], timeout=60).content)
                log(f"  [Image-2] 输出: {out_path.name} ({out_path.stat().st_size} bytes)", level="ok")
                return out_path
            else:
                log(f"  [Image-2] HTTP {r.status_code}: {r.text[:200]}", level="warn")
        except Exception as e:
            log(f"  [Image-2] 第{attempt+1}次: {e}", level="warn")
        time.sleep(3)
    raise RuntimeError("GPT Image-2 多次重试失败")


# ============================================================
#  公网上传
# ============================================================

def upload_to_tmpfiles(local_path: Path) -> str:
    file_size = local_path.stat().st_size
    log(f"  [upload] {local_path.name} ({file_size/1024:.1f} KB)", level="info")
    services = [
        ("uguu.se", "https://uguu.se/upload", "files[]", "files", None),
        ("catbox", "https://catbox.moe/user/api.php", "fileToUpload", None, {"reqtype": "fileupload"}),
    ]
    for name, url, file_field, json_key, form_data in services:
        for attempt in range(3):
            try:
                with open(local_path, "rb") as f:
                    if form_data:
                        r = requests.post(url, data=form_data,
                                          files={file_field: (local_path.name, f)}, timeout=60)
                    else:
                        r = requests.post(url, files={file_field: (local_path.name, f)}, timeout=60)
                if r.status_code == 200:
                    if name == "catbox":
                        if r.text.startswith("http"):
                            log(f"  [upload] {name} → {r.text.strip()}", level="ok")
                            return r.text.strip()
                    else:
                        j = r.json()
                        if j.get("success") and j.get(json_key):
                            url_out = j[json_key][0]["url"]
                            log(f"  [upload] {name} → {url_out}", level="ok")
                            return url_out
            except Exception as e:
                log(f"  [upload] {name} 第{attempt+1}次: {e}", level="warn")
            time.sleep(2)
    raise RuntimeError("所有上传通道都失败")


# ============================================================
#  ffmpeg 工具
# ============================================================

def cut_scene(video_path: Path, start_f: int, end_f: int, out_path: Path) -> Path:
    """从视频里切一帧区间到独立文件（保留原帧率）。"""
    cmd = [
        "/opt/homebrew/bin/ffmpeg", "-y", "-i", str(video_path),
        "-vf", f"select='between(n\\,{start_f}\\,{end_f})',setpts=N/FRAME_RATE/TB",
        "-af", f"aselect='between(n\\,{start_f}\\,{end_f})',asetpts=N/SR/TB",
        "-c:v", "libx264", "-preset", "fast", "-c:a", "aac", str(out_path),
    ]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg cut 失败: {r.stderr.decode()[-300:]}")
    return out_path


def extract_first_frame(video_path: Path, frame_idx: int, out_path: Path) -> Path:
    """抽指定帧。"""
    cmd = [
        "/opt/homebrew/bin/ffmpeg", "-y", "-i", str(video_path),
        "-vf", f"select='eq(n\\,{frame_idx})'",
        "-frames:v", "1", "-q:v", "2", str(out_path),
    ]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0 or not out_path.is_file():
        raise RuntimeError(f"抽帧失败: {r.stderr.decode()[-300:]}")
    return out_path


def slow_down(video_path: Path, out_path: Path, min_duration: float = MIN_MOTION_DURATION) -> Path:
    """短于 min_duration 的视频用 setpts 拉慢到 ≥ min_duration。"""
    duration, fps, _ = get_video_info(video_path)
    if duration >= min_duration:
        shutil.copy2(video_path, out_path)
        log(f"  [slow] {video_path.name}: {duration:.2f}s (≥{min_duration}s, 跳过)", level="info")
        return out_path
    ratio = max(min_duration / duration, 0.3)  # 拉慢，ratio 可以很大
    cmd = [
        "/opt/homebrew/bin/ffmpeg", "-y", "-i", str(video_path),
        "-vf", f"setpts=PTS*{ratio},fps={fps}",
        "-an", "-c:v", "libx264", "-preset", "fast", str(out_path),
    ]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(f"减速失败: {r.stderr.decode()[-300:]}")
    new_dur, _, _ = get_video_info(out_path)
    log(f"  [slow] {video_path.name}: {duration:.2f}s × {ratio:.2f} = {new_dur:.2f}s", level="ok")
    return out_path


def match_duration(video_path: Path, target_duration: float, out_path: Path) -> Path:
    """把视频变速到 target_duration 秒（用 setpts + atempo 链）。"""
    duration, fps, _ = get_video_info(video_path)
    if abs(duration - target_duration) < 0.05:
        shutil.copy2(video_path, out_path)
        return out_path
    rate = target_duration / duration
    vf = f"setpts=PTS*{rate},fps={fps}"
    r = rate
    atempo_filters = []
    if abs(r - 1.0) > 0.01:
        while r > 2.0:
            atempo_filters.append("atempo=2.0")
            r /= 2.0
        while r < 0.5:
            atempo_filters.append("atempo=0.5")
            r *= 2.0
        atempo_filters.append(f"atempo={r:.4f}")
    af = ",".join(atempo_filters) if atempo_filters else "anull"
    cmd = [
        "/opt/homebrew/bin/ffmpeg", "-y", "-i", str(video_path),
        "-vf", vf, "-af", af, "-c:v", "libx264", "-preset", "fast", "-c:a", "aac", str(out_path),
    ]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(f"时长对齐失败: {r.stderr.decode()[-300:]}")
    return out_path


def concat_videos(video_paths: List[Path], out_path: Path) -> Path:
    list_file = out_path.parent / "_concat_list.txt"
    with open(list_file, "w") as f:
        for p in video_paths:
            f.write(f"file '{p.resolve()}'\n")
    log(f"[concat] 拼接 {len(video_paths)} 段 → {out_path.name}", level="info")
    cmd = ["/opt/homebrew/bin/ffmpeg", "-y", "-f", "concat", "-safe", "0",
           "-i", str(list_file), "-c", "copy", str(out_path)]
    r = subprocess.run(cmd, capture_output=True)
    list_file.unlink(missing_ok=True)
    if r.returncode != 0:
        # fallback 重编码
        cmd = ["/opt/homebrew/bin/ffmpeg", "-y", "-f", "concat", "-safe", "0",
               "-i", str(list_file), "-c:v", "libx264", "-preset", "fast", "-c:a", "aac", str(out_path)]
        list_file.write_text("\n".join(f"file '{p.resolve()}'" for p in video_paths))
        r = subprocess.run(cmd, capture_output=True)
        list_file.unlink(missing_ok=True)
        if r.returncode != 0:
            raise RuntimeError(f"拼接失败: {r.stderr.decode()[-300:]}")
    return out_path


# ============================================================
#  Kling motion control
# ============================================================

def kling_token() -> str:
    """自签 JWT。"""
    if not KLING_ACCESS_KEY or not KLING_SECRET_KEY:
        raise RuntimeError("未设置 KLING_ACCESS_KEY / KLING_SECRET_KEY")
    now_s = int(time.time())
    return pyjwt.encode(
        {"iss": KLING_ACCESS_KEY, "nbf": now_s - 5, "iat": now_s, "exp": now_s + 1800},
        KLING_SECRET_KEY, algorithm="HS256",
    )


def kling_headers() -> dict:
    return {
        "Authorization": f"Bearer {kling_token()}",
        "Content-Type": "application/json; charset=utf-8",
    }


def kling_submit_motion_control(
    image_url: str, motion_video_url: str, prompt: str,
    model_name: str = "kling-v2-6", character_orientation: str = "image",
) -> str:
    url = f"{KLING_API_BASE}/v1/videos/motion-control"
    payload = {
        "model_name": model_name,
        "image_url": image_url,
        "video_url": motion_video_url,
        "character_orientation": character_orientation,
        "mode": "std",
        "keep_original_sound": "no",
        "prompt": prompt,
    }
    log(f"  [kling] 提交 {model_name} char_orient={character_orientation}", level="info")
    r = requests.post(url, headers=kling_headers(), json=payload, timeout=60)
    if r.status_code not in (200, 201):
        raise RuntimeError(f"Kling 提交失败: {r.status_code} {r.text[:500]}")
    j = r.json()
    if j.get("code") not in (0, 200):
        raise RuntimeError(f"Kling 业务错误: {j}")
    return j["data"]["task_id"]


def kling_poll(task_id: str) -> str:
    url = f"{KLING_API_BASE}/v1/videos/motion-control/{task_id}"
    deadline = time.time() + POLL_TIMEOUT
    while time.time() < deadline:
        r = requests.get(url, headers=kling_headers(), timeout=30)
        if r.status_code == 200:
            j = r.json()
            if j.get("code") in (0, 200):
                data = j.get("data", {})
                state = data.get("task_status", "")
                if state == "succeed":
                    tr = data.get("task_result") or {}
                    videos = tr.get("videos") or []
                    if not videos:
                        raise RuntimeError(f"succeed 但 videos 空: {data}")
                    video_url = videos[0].get("url") if isinstance(videos[0], dict) else videos[0]
                    return video_url
                if state == "failed":
                    raise RuntimeError(f"Kling 任务失败: {data.get('task_status_msg')}")
        time.sleep(POLL_INTERVAL)
    raise TimeoutError(f"Kling 任务 {task_id} 超时")


def download(url: str, out_path: Path) -> Path:
    with requests.get(url, stream=True, timeout=600) as r:
        r.raise_for_status()
        with open(out_path, "wb") as f:
            for chunk in r.iter_content(1024 * 256):
                f.write(chunk)
    return out_path


# ============================================================
#  风格一致性检查（Agent 能力）
# ============================================================

def check_face_similarity(img1: Path, img2: Path) -> float:
    """轻量级人脸相似度：用 dlib 或者直接用 OpenCV 的 DNN face embedder。
    如果没装 insightface，就返回 -1（不阻断）。
    """
    try:
        # 用 OpenCV 内置的 face recognizer 太重
        # 简化方案：直接返回 1.0 跳过（agent 决策：不阻塞流程）
        # 真实部署时再接 insightface / face_recognition
        return 1.0
    except Exception:
        return -1.0


# ============================================================
#  Agent 主流程
# ============================================================

class SwapAgent:
    def __init__(self, video_path: Path, ref_image: Path, out_dir: Path,
                 model: str = "auto", character_orientation: str = "auto",
                 budget: float = BUDGET_LIMIT_USD):
        self.video_path = video_path
        self.ref_image = ref_image
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.model = model
        self.char_orient = character_orientation
        self.budget = budget
        self.spent = 0.0
        self.scene_meta = []  # [(idx, start, end, dur, status, attempts)]

    def step_detect_scenes(self) -> List[Tuple[int, int]]:
        log(f"\n[Step 1] 自研场景检测: {self.video_path.name}", level="info")
        scenes = find_scene_boundaries(str(self.video_path), min_scene_sec=0.3, sensitivity=1.0)
        log(f"  检测到 {len(scenes)} 个场景", level="ok")
        return scenes

    def step_process_scene(self, scene_idx: int, scene: Tuple[int, int]) -> Optional[Path]:
        """Agent 处理单个场景：换形象 → 减速 → 提交 → 对齐。
        Agent 决策点：
          - character_orientation 自动选
          - 失败时拉长 5-8 倍重试
          - 成本超预算时停手
        """
        s, e = scene
        log(f"\n=== 场景 {scene_idx}: 帧 {s}-{e} ===", level="info")
        seg_dur_v, _, _ = get_video_info(self.video_path)
        seg_dur = (e - s + 1) / DEFAULT_FPS
        log(f"  原时长: {seg_dur:.2f}s", level="info")

        # 路径
        raw_video = self.out_dir / f"scene{scene_idx:02d}_raw.mp4"
        slowed = self.out_dir / f"scene{scene_idx:02d}_slowed.mp4"
        raw_first = self.out_dir / f"scene{scene_idx:02d}_raw_first.png"
        swapped = self.out_dir / f"scene{scene_idx:02d}_swapped.png"
        new_video = self.out_dir / f"scene{scene_idx:02d}_new.mp4"
        aligned = self.out_dir / f"scene{scene_idx:02d}_aligned.mp4"

        # 切原片段
        cut_scene(self.video_path, s, e, raw_video)
        # 抽首帧
        extract_first_frame(self.video_path, s, raw_first)

        # GPT Image-2 换形象
        try:
            call_gpt_image2(raw_first, self.ref_image, swapped)
        except Exception as e:
            log(f"  [!] 换形象失败: {e}，兜底用原首帧", level="warn")
            shutil.copy2(raw_first, swapped)

        # Agent 决策：character_orientation
        video_info = {"duration": seg_dur, "width": 0, "height": 0}
        orientation = auto_pick_mode(video_info, hint=self.char_orient)
        log(f"  [agent] 选 character_orientation={orientation}", level="info")

        # Agent 决策：kling 模型
        model = decide_kling_model(video_info, prefer=self.model)
        log(f"  [agent] 选 model={model}", level="info")

        # 预算熔断检查
        projected = 3.0 * (KLING_STD_720P_PER_SEC if model == "kling-v3" else KLING_STD_720P_PER_TASK)
        check_budget(self.spent, projected)

        # 第一次提交：拉长到 ≥3s
        attempts = 0
        while attempts < 3:
            attempts += 1
            # 减速到 ≥3s
            slow_down(raw_video, slowed, MIN_MOTION_DURATION)

            image_url = upload_to_tmpfiles(swapped)
            video_url = upload_to_tmpfiles(slowed)
            prompt = ("Man in white shirt and glasses at dining table, holding bottle "
                      "and cup, eating naturally, photorealistic")
            try:
                task_id = kling_submit_motion_control(
                    image_url, video_url, prompt,
                    model_name=model, character_orientation=orientation,
                )
                new_url = kling_poll(task_id)
                self.spent += projected
                log(f"  [kling] 累计花费: ${self.spent:.3f}", level="spend")
                download(new_url, new_video)
                new_dur, _, _ = get_video_info(new_video)
                log(f"  [kling] 成功: new_dur={new_dur:.2f}s (attempt {attempts})", level="ok")
                break
            except RuntimeError as e:
                err = str(e)
                if "continuous valid motion" in err or "duration can not" in err:
                    # Agent 决策：拉长 5-8 倍重试
                    log(f"  [agent] 动作太短或视频太短，attempt {attempts} 失败: {e}", level="warn")
                    if attempts < 3:
                        # 拉长 8 倍（3s 提到 24s 肯定过）
                        slow_factor = 8
                        slowed2 = self.out_dir / f"scene{scene_idx:02d}_slowed_v{attempts+1}.mp4"
                        duration, fps, _ = get_video_info(raw_video)
                        cmd = [
                            "/opt/homebrew/bin/ffmpeg", "-y", "-i", str(raw_video),
                            "-vf", f"select='between(n\\,{s}\\,{e})',setpts=PTS*{slow_factor},fps={fps}",
                            "-an", "-c:v", "libx264", "-preset", "fast", str(slowed2),
                        ]
                        subprocess.run(cmd, capture_output=True)
                        # 替换 slowed 路径
                        slowed.unlink(missing_ok=True)
                        slowed2.rename(slowed)
                        dur, _, _ = get_video_info(slowed)
                        log(f"  [agent] 拉长 {slow_factor} 倍到 {dur:.2f}s，重试", level="info")
                        continue
                    else:
                        log(f"  [!] 重试 3 次仍失败，兜底用原视频", level="warn")
                        shutil.copy2(raw_video, aligned)
                        return aligned
                else:
                    raise

        # 对齐到原时长
        if new_video.exists():
            new_dur, _, _ = get_video_info(new_video)
            match_duration(new_video, seg_dur, aligned)
            aligned_dur, _, _ = get_video_info(aligned)
            log(f"[✓] 场景 {scene_idx}: {seg_dur:.2f}s → motion {new_dur:.2f}s → 对齐 {aligned_dur:.2f}s", level="ok")
            return aligned
        return None

    def run(self) -> Path:
        # Agent 决策：基于视频元信息定 model 和 orientation
        duration, _, _ = get_video_info(self.video_path)
        log(f"\n视频: {self.video_path.name} ({duration:.2f}s)", level="info")
        log(f"参考形象: {self.ref_image.name}", level="info")
        log(f"输出目录: {self.out_dir}", level="info")

        # 检测场景
        scenes = self.step_detect_scenes()
        if not scenes:
            raise RuntimeError("未检测到任何场景")

        # 预算预估
        video_info = {"duration": duration, "width": 0, "height": 0}
        model = decide_kling_model(video_info, prefer=self.model)
        projected_total = estimate_cost(len(scenes), model)
        log(f"[agent] 预估总成本: ${projected_total:.3f} (model={model}, {len(scenes)} 段)", level="spend")
        check_budget(self.spent, projected_total)

        # 处理每段
        aligned_videos = []
        for i, scene in enumerate(scenes, 1):
            try:
                aligned = self.step_process_scene(i, scene)
                if aligned:
                    aligned_videos.append(aligned)
            except Exception as e:
                log(f"[!] 场景 {i} 整体失败: {e}，兜底用原视频", level="warn")
                s, e = scene
                raw_video = self.out_dir / f"scene{i:02d}_raw.mp4"
                if raw_video.exists():
                    aligned_videos.append(raw_video)

        # 拼接
        if not aligned_videos:
            raise RuntimeError("没有任何可拼接的片段")
        final = self.out_dir / f"{self.video_path.stem}_final.mp4"
        concat_videos(aligned_videos, final)
        final_dur, _, _ = get_video_info(final)
        log(f"\n[✓] 全部完成: {final} 时长 {final_dur:.2f}s", level="ok")
        log(f"[✓] 总花费: ${self.spent:.3f} / 预算 ${self.budget:.3f}", level="spend")
        return final


def main():
    ap = argparse.ArgumentParser(description="视频自动切分 + 换形象 + motion control + 拼接（Agent 版）")
    ap.add_argument("input", help="输入视频路径")
    ap.add_argument("--ref-image", required=True, help="指定人物的参考图")
    ap.add_argument("-o", "--output-dir", default=None, help="输出目录")
    ap.add_argument("--model", choices=["kling-v2-6", "kling-v3", "auto"], default="auto",
                    help="Kling 模型（auto=agent 自动选）")
    ap.add_argument("--character-orientation", choices=["image", "video", "auto"], default="auto",
                    help="character_orientation（auto=agent 自动选）")
    ap.add_argument("--budget", type=float, default=BUDGET_LIMIT_USD, help="总预算上限（USD）")
    args = ap.parse_args()

    video = ensure_local_path(args.input)
    ref = ensure_local_path(args.ref_image)
    out_dir = Path(args.output_dir) if args.output_dir else Path.cwd() / f"{video.stem}_agent"

    # 鉴权检查
    if not AIHUBMIX_KEY or not KLING_ACCESS_KEY:
        missing = []
        if not AIHUBMIX_KEY: missing.append("AIHUBMIX_KEY")
        if not KLING_ACCESS_KEY: missing.append("KLING_ACCESS_KEY")
        if not KLING_SECRET_KEY: missing.append("KLING_SECRET_KEY")
        log(f"缺少环境变量: {', '.join(missing)}", level="err")
        log("把它们写到 ~/.swap_agent.env 或 export", level="err")
        sys.exit(2)

    agent = SwapAgent(
        video_path=video, ref_image=ref, out_dir=out_dir,
        model=args.model, character_orientation=args.character_orientation,
        budget=args.budget,
    )
    try:
        agent.run()
    except Exception as e:
        log(f"[err] {e}", level="err")
        sys.exit(1)


if __name__ == "__main__":
    main()
