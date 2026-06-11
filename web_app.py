#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
web_app.py
FastAPI 后端：
  - GET  /                  → 静态页面
  - GET  /api/serve/<file>  → 提供产物文件（含场景 mp4、首帧、最终视频）
  - POST /api/run           → 启动一次 agent 任务（异步）
  - GET  /api/stream        → SSE 实时日志
  - GET  /api/status        → 任务当前状态
"""
import asyncio
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Optional

# 在 import 我们的模块前先处理 env
_env_path = Path.home() / ".swap_agent.env"
if _env_path.is_file():
    for _line in _env_path.read_text().splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            k, v = _line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())

from fastapi import FastAPI, UploadFile, File, Form, BackgroundTasks, HTTPException
from fastapi.responses import HTMLResponse, FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

WORKSPACE = Path(os.environ.get("SWAP_WORKSPACE", "/Users/ahs/Documents/minimax_project"))
JOBS_DIR = WORKSPACE / "jobs"
JOBS_DIR.mkdir(parents=True, exist_ok=True)
WEB_DIR = Path(__file__).parent / "web"

app = FastAPI(title="Swap Agent Web UI", version="1.0")
app.mount("/static", StaticFiles(directory=str(WEB_DIR / "static")), name="static")


# ============================================================
#  Job 管理
# ============================================================

class JobInfo:
    def __init__(self, job_id: str, video_path: Path, ref_path: Path,
                 model: str = "kling-v3", orientation: str = "image",
                 budget: float = 10.0):
        self.job_id = job_id
        self.video_path = video_path
        self.ref_path = ref_path
        self.model = model
        self.orientation = orientation
        self.budget = budget
        self.work_dir = JOBS_DIR / job_id
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.progress_file = self.work_dir / "progress.jsonl"
        self.status_file = self.work_dir / "status.json"
        self.final_video: Optional[Path] = None
        self.error: Optional[str] = None
        self.started_at = time.time()
        self.finished_at: Optional[float] = None
        # 初始化状态
        self._write_status({
            "job_id": job_id, "state": "queued",
            "video": str(video_path.name), "ref": str(ref_path.name),
            "model": model, "orientation": orientation, "budget": budget,
        })

    def _write_status(self, data: dict):
        data["ts"] = time.time()
        self.status_file.write_text(json.dumps(data, ensure_ascii=False, indent=2))

    def mark_running(self):
        self._write_status(self._read_status() | {"state": "running"})

    def mark_done(self, final: Path):
        self.final_video = final
        self.finished_at = time.time()
        st = self._read_status()
        st["state"] = "done"
        st["final_video"] = str(final.relative_to(WORKSPACE))
        st["duration_sec"] = self.finished_at - self.started_at
        self._write_status(st)

    def mark_failed(self, err: str):
        self.error = err
        self.finished_at = time.time()
        st = self._read_status()
        st["state"] = "failed"
        st["error"] = err
        self._write_status(st)

    def _read_status(self) -> dict:
        if self.status_file.exists():
            return json.loads(self.status_file.read_text())
        return {}


jobs: dict[str, JobInfo] = {}


def get_job(job_id: str) -> JobInfo:
    if job_id not in jobs:
        raise HTTPException(404, "job not found")
    return jobs[job_id]


# ============================================================
#  后台任务：跑 agent
# ============================================================

async def run_agent_task(job: JobInfo):
    """在后台跑 swap_agent.main()，捕获 stdout 写到 progress.jsonl。"""
    # 改写 sys.argv 让 swap_agent 用我们指定的输入
    script = WORKSPACE / "swap_agent.py"
    cmd = [
        "python3", str(script),
        str(job.video_path),
        "--ref-image", str(job.ref_path),
        "--model", job.model,
        "--character-orientation", job.orientation,
        "--budget", str(job.budget),
        "-o", str(job.work_dir),
    ]
    job.mark_running()
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            cwd=str(WORKSPACE),
        )
        # 流式把 stdout 写入 progress 文件
        with job.progress_file.open("wb") as f:
            f.write(b"")
        async for line in proc.stdout:
            f.write(line)
            await f.drain()
        rc = await proc.wait()
        # 找 final 视频
        final = job.work_dir / f"{job.video_path.stem}_final.mp4"
        if rc == 0 and final.exists():
            job.mark_done(final)
        else:
            tail = job.progress_file.read_text().splitlines()[-10:]
            err = "\n".join(tail) if tail else f"exit {rc}"
            job.mark_failed(f"agent exit {rc}\n{err}")
    except Exception as e:
        job.mark_failed(str(e))


# ============================================================
#  API
# ============================================================

@app.get("/", response_class=HTMLResponse)
async def index():
    html_path = WEB_DIR / "index.html"
    return HTMLResponse(html_path.read_text())


@app.get("/api/serve/{path:path}")
async def serve(path: str):
    """提供产物文件（限定在 jobs 目录里）。"""
    target = (JOBS_DIR / path).resolve()
    if not str(target).startswith(str(JOBS_DIR.resolve())):
        raise HTTPException(403, "forbidden")
    if not target.is_file():
        raise HTTPException(404, "not found")
    return FileResponse(target)


@app.get("/api/status/{job_id}")
async def status(job_id: str):
    job = get_job(job_id)
    if job.status_file.exists():
        return json.loads(job.status_file.read_text())
    return {"state": "unknown"}


@app.get("/api/progress/{job_id}")
async def progress(job_id: str):
    """SSE：实时推送 agent 日志和状态变化。"""
    job = get_job(job_id)
    last_ts = 0.0
    last_status_ts = 0.0

    async def gen():
        nonlocal last_ts, last_status_ts
        # 先发历史日志
        if job.progress_file.exists():
            for line in job.progress_file.read_text().splitlines():
                try:
                    obj = json.loads(line)
                    yield f"data: {json.dumps({'type':'log','entry':obj})}\n\n"
                except Exception:
                    pass
        # 实时跟踪
        while True:
            await asyncio.sleep(0.5)
            try:
                if job.progress_file.exists():
                    with job.progress_file.open() as f:
                        lines = f.readlines()
                    for line in lines:
                        try:
                            obj = json.loads(line)
                            if obj.get("ts", 0) > last_ts:
                                yield f"data: {json.dumps({'type':'log','entry':obj})}\n\n"
                                last_ts = obj["ts"]
                        except Exception:
                            pass
                if job.status_file.exists():
                    st = json.loads(job.status_file.read_text())
                    if st.get("ts", 0) > last_status_ts:
                        yield f"data: {json.dumps({'type':'status','status':st})}\n\n"
                        last_status_ts = st["ts"]
                        if st.get("state") in ("done", "failed"):
                            yield f"event: end\ndata: {json.dumps({'type':'end'})}\n\n"
                            return
            except Exception as e:
                yield f"data: {json.dumps({'type':'error','msg':str(e)})}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")


class RunRequest(BaseModel):
    model: str = "kling-v3"
    orientation: str = "image"
    budget: float = 10.0


@app.post("/api/run")
async def run(req: RunRequest, video: UploadFile = File(...), ref: UploadFile = File(...), bg: BackgroundTasks = None):
    """上传视频和参考图，异步启动任务。"""
    job_id = f"job_{int(time.time())}_{os.urandom(3).hex()}"
    work = JOBS_DIR / job_id
    work.mkdir(parents=True, exist_ok=True)

    # 保存上传文件
    video_path = work / f"input_{video.filename}"
    with video_path.open("wb") as f:
        shutil.copyfileobj(video.file, f)
    ref_path = work / f"ref_{ref.filename}"
    with ref_path.open("wb") as f:
        shutil.copyfileobj(ref.file, f)

    job = JobInfo(
        job_id=job_id,
        video_path=video_path,
        ref_path=ref_path,
        model=req.model,
        orientation=req.orientation,
        budget=req.budget,
    )
    jobs[job_id] = job

    # 启动后台任务
    asyncio.create_task(run_agent_task(job))
    return {"job_id": job_id}


@app.get("/api/jobs")
async def list_jobs():
    """列出所有 job（按时间倒序）。"""
    items = []
    for jid, job in sorted(jobs.items(), reverse=True):
        if job.status_file.exists():
            items.append(json.loads(job.status_file.read_text()))
    return {"jobs": items}


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8765))
    print(f"启动 Swap Agent Web UI: http://localhost:{port}")
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="warning")
