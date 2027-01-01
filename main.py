from __future__ import annotations

import json
import math
import os
import random
import shutil
import struct
import subprocess
import urllib.request
import uuid
import wave
from pathlib import Path
from typing import Dict, List, Literal, Optional

from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, Field

OUTPUT_ROOT = Path("/tmp/kathaflow_outputs")
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()

WIDTH, HEIGHT, FPS = 1280, 720, 12

PALETTES = {
    "anime": ["#0ea5e9", "#8b5cf6", "#f472b6"],
    "3d_stylized": ["#f59e0b", "#38bdf8", "#a855f7"],
    "cyberpunk": ["#00e5ff", "#ff2e97", "#ffd166"],
    "watercolor_folk": ["#10b981", "#fbbf24", "#fb7185"],
}


class StoryRequest(BaseModel):
    prompt: str = Field(..., min_length=5, max_length=2000)
    language: Literal["en", "te", "bi"] = "en"
    style: Literal["anime", "3d_stylized", "cyberpunk", "watercolor_folk"] = "anime"
    music_mood: Literal["epic", "emotional", "energetic", "dreamy"] = "epic"
    min_duration_sec: int = Field(default=300, ge=30, le=1800)
    scene_duration_sec: int = Field(default=10, ge=5, le=15)
    include_song: bool = True


class ProjectState(BaseModel):
    project_id: str
    status: Literal["queued", "running", "completed", "failed"] = "queued"
    progress_pct: int = 0
    current_agent: str = "queued"
    message: str = "Queued"
    request: StoryRequest
    characters: List[dict] = Field(default_factory=list)
    scenes: List[dict] = Field(default_factory=list)
    output_video_path: Optional[str] = None
    error: Optional[str] = None
    agent_logs: List[str] = Field(default_factory=list)


app = FastAPI(title="KathaFlow AI Backend", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
PROJECTS: Dict[str, ProjectState] = {}


def _hex_rgb(h: str):
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _call_gemini_json(prompt: str):
    if not GEMINI_API_KEY:
        return None
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"gemini-2.5-flash:generateContent?key={GEMINI_API_KEY}"
    )
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"responseMimeType": "application/json"},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return json.loads(data["candidates"][0]["content"]["parts"][0]["text"])
    except Exception:
        return None


def _synth_wav(path: Path, duration_sec: int, mood: str):
    sr = 16000
    scales = {
        "epic": [220.0, 261.63, 293.66, 329.63, 392.0, 440.0],
        "emotional": [220.0, 246.94, 261.63, 329.63, 349.23, 440.0],
        "energetic": [293.66, 349.23, 392.0, 440.0, 523.25, 587.33],
        "dreamy": [261.63, 293.66, 329.63, 392.0, 440.0, 523.25],
    }
    scale = scales.get(mood, scales["epic"])
    pattern = [0, 2, 4, 2, 5, 4, 3, 1]
    with wave.open(str(path), "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        for sec in range(duration_sec):
            freq = scale[pattern[sec % len(pattern)]]
            bass = scale[0] / 2.0
            buf = bytearray()
            for n in range(sr):
                t = sec + n / sr
                env = 0.55 + 0.45 * math.sin(math.pi * (n / sr))
                val = (
                    0.35 * math.sin(2 * math.pi * freq * t)
                    + 0.22 * math.sin(2 * math.pi * (freq * 1.5) * t)
                    + 0.28 * math.sin(2 * math.pi * bass * t)
                ) * env
                buf.extend(struct.pack("<h", max(-32767, min(32767, int(val * 13000)))))
            wf.writeframes(bytes(buf))


def _render_frame(sc: dict, out_png: Path, style: str):
    pal = PALETTES.get(style, PALETTES["anime"])
    c1 = _hex_rgb(pal[(sc["index"] - 1) % len(pal)])
    c2 = _hex_rgb(pal[sc["index"] % len(pal)])
    img = Image.new("RGB", (WIDTH, HEIGHT), (8, 12, 26))
    draw = ImageDraw.Draw(img)
    for y in range(0, HEIGHT, 2):
        ratio = y / HEIGHT
        r = min(255, int(8 + c2[0] * 0.35 * ratio))
        g = min(255, int(12 + c2[1] * 0.30 * ratio))
        b = min(255, int(26 + c1[2] * 0.45 * ratio))
        draw.line([(0, y), (WIDTH, y)], fill=(r, g, b), width=2)
    cx, cy = int(WIDTH * (0.5 + 0.1 * math.sin(sc["index"]))), int(HEIGHT * 0.38)
    for rad in range(160, 20, -28):
        k = 1 - rad / 180
        draw.ellipse((cx - rad, cy - rad, cx + rad, cy + rad), fill=(min(255, int(c1[0] * k + 25)), min(255, int(c1[1] * k + 30)), min(255, int(c1[2] * k + 45))))
    rng = random.Random(sc["index"] * 131)
    for _ in range(36):
        sx, sy = rng.randint(20, WIDTH - 20), rng.randint(20, int(HEIGHT * 0.65))
        draw.ellipse((sx - 2, sy - 2, sx + 2, sy + 2), fill=(240, 248, 255))
    if sc["is_song_segment"]:
        draw.ellipse((270, 360, 440, 530), outline=(255, 215, 102), width=4)
    draw.ellipse((328, 392, 382, 446), fill=(245, 248, 255))
    draw.polygon([(312, 520), (355, 446), (398, 520)], fill=(235, 242, 255))
    font = ImageFont.load_default()
    draw.rounded_rectangle((40, 30, 370, 72), radius=14, fill=(10, 14, 28), outline=c1, width=2)
    draw.text((56, 46), f"SCENE {sc['index']} • {sc['camera'].upper()}", fill=(245, 248, 255), font=font)
    if sc["is_song_segment"]:
        draw.rounded_rectangle((WIDTH - 220, 30, WIDTH - 40, 72), radius=14, fill=(45, 18, 40), outline=(255, 215, 102), width=2)
        draw.text((WIDTH - 196, 46), "SONG CHORUS", fill=(255, 224, 102), font=font)
    draw.rounded_rectangle((60, HEIGHT - 130, WIDTH - 60, HEIGHT - 36), radius=16, fill=(5, 8, 18), outline=(90, 120, 175), width=2)
    draw.text((88, HEIGHT - 110), f"{sc['speaker']} | {sc['title']}", fill=c1, font=font)
    draw.text((88, HEIGHT - 82), sc["dialogue"][:110], fill=(245, 248, 255), font=font)
    img.save(out_png)


def _srt_time(s: float) -> str:
    return f"{int(s//3600):02d}:{int((s%3600)//60):02d}:{int(s%60):02d},{int((s-int(s))*1000):03d}"


def run_pipeline(state: ProjectState):
    work = OUTPUT_ROOT / state.project_id
    work.mkdir(parents=True, exist_ok=True)
    req = state.request
    try:
        state.status = "running"
        state.progress_pct = 15
        state.message = "Designing consistent characters..."
        base_seed = abs(hash(req.prompt)) % 80000 + 10000
        names = ["ఆర్య (Aarya)", "కిరణ్ (Kiran)", "విక్రమ్ (Vikram)"] if req.language in ("te", "bi") else ["Aarya", "Kiran", "Vikram"]
        state.characters = [{"name": n, "seed": base_seed + i} for i, n in enumerate(names)]
        state.agent_logs.append(f"Character Bible locked {len(names)} characters.")

        state.progress_pct = 35
        total_scenes = max(1, math.ceil(req.min_duration_sec / req.scene_duration_sec))
        state.message = f"Writing {total_scenes} scenes..."
        cams = ["Wide Pan", "Close-Up Singing", "Orbit Track", "Sky Tilt", "Push-In"]
        beats = ["Opening", "First Spark", "Melody", "Journey", "Challenge", "Chorus", "Climax", "Dawn"]
        scenes = []
        live = _call_gemini_json(
            f"Return JSON with key 'scenes' ({total_scenes} items) for story: {req.prompt}. "
            "Each item: title, camera, speaker, dialogue, is_song_segment."
        )
        if live and isinstance(live.get("scenes"), list) and len(live["scenes"]) >= total_scenes:
            for i, raw in enumerate(live["scenes"][:total_scenes], 1):
                scenes.append({
                    "index": i, "title": str(raw.get("title", f"Scene {i}")),
                    "camera": str(raw.get("camera", cams[i % len(cams)])),
                    "speaker": str(raw.get("speaker", names[i % len(names)])),
                    "dialogue": str(raw.get("dialogue", "")),
                    "is_song_segment": bool(raw.get("is_song_segment", False)),
                    "duration_sec": req.scene_duration_sec,
                })
        else:
            for i in range(total_scenes):
                is_song = req.include_song and (i % 5 in (2, 3))
                beat = beats[min(len(beats) - 1, int(i / total_scenes * len(beats)))]
                scenes.append({
                    "index": i + 1,
                    "title": f"{beat} #{i+1}",
                    "camera": cams[i % len(cams)],
                    "speaker": names[i % len(names)],
                    "dialogue": (
                        f"Rise up, sing louder! (Chorus {i+1})"
                        if is_song
                        else f"{beat}: {req.prompt[:72]}"
                    ),
                    "is_song_segment": is_song,
                    "duration_sec": req.scene_duration_sec,
                })
        state.scenes = scenes
        total_sec = sum(s["duration_sec"] for s in scenes)
        state.agent_logs.append(f"Story Architect created {len(scenes)} scenes ({total_sec}s).")

        state.progress_pct = 55
        state.message = "Synthesizing soundtrack WAV..."
        wav_path = work / "soundtrack.wav"
        _synth_wav(wav_path, total_sec, req.music_mood)
        state.agent_logs.append(f"Music Director rendered {total_sec}s soundtrack.")

        state.progress_pct = 75
        state.message = "Rendering scene frames..."
        concat_lines = []
        srt_lines = []
        cursor = 0.0
        for sc in scenes:
            png = work / f"s_{sc['index']:03d}.png"
            clip = work / f"c_{sc['index']:03d}.mp4"
            _render_frame(sc, png, req.style)
            subprocess.run([
                "ffmpeg", "-y", "-loop", "1", "-i", str(png),
                "-t", str(sc["duration_sec"]), "-r", str(FPS),
                "-c:v", "libx264", "-preset", "ultrafast", "-tune", "stillimage",
                "-pix_fmt", "yuv420p", "-crf", "28", str(clip)
            ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            concat_lines.append(f"file '{clip.name}'\n")
            srt_lines.append(f"{sc['index']}\n{_srt_time(cursor)} --> {_srt_time(cursor + sc['duration_sec'] - 0.1)}\n{sc['speaker']}: {sc['dialogue']}\n")
            cursor += sc["duration_sec"]

        (work / "concat.txt").write_text("".join(concat_lines), encoding="utf-8")
        (work / "subtitles.srt").write_text("\n".join(srt_lines), encoding="utf-8")

        state.progress_pct = 90
        state.message = "Stitching final MP4..."
        out_mp4 = work / f"{state.project_id}_final.mp4"
        subprocess.run([
            "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(work / "concat.txt"),
            "-i", str(wav_path), "-c:v", "copy", "-c:a", "aac", "-b:a", "96k",
            "-shortest", "-movflags", "+faststart", str(out_mp4)
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        state.output_video_path = str(out_mp4)
        state.progress_pct = 100
        state.status = "completed"
        state.message = f"Ready! {total_sec}s MP4 rendered."
        state.agent_logs.append(f"FFmpeg finished {out_mp4.name}")
    except Exception as exc:
        state.status = "failed"
        state.error = str(exc)
        state.message = f"Error: {exc}"
        state.agent_logs.append(f"ERROR: {exc}")


@app.get("/health")
def health():
    return {"status": "ok", "ffmpeg": bool(shutil.which("ffmpeg"))}


@app.post("/api/projects", response_model=ProjectState, status_code=202)
def create_project(req: StoryRequest, bg: BackgroundTasks):
    pid = f"kf_{uuid.uuid4().hex[:10]}"
    st = ProjectState(project_id=pid, request=req)
    PROJECTS[pid] = st
    bg.add_task(run_pipeline, st)
    return st


@app.get("/api/projects/{project_id}", response_model=ProjectState)
def get_project(project_id: str):
    if project_id not in PROJECTS:
        raise HTTPException(status_code=404, detail="Project not found")
    return PROJECTS[project_id]


@app.get("/api/projects/{project_id}/download")
def download(project_id: str):
    st = PROJECTS.get(project_id)
    if not st or st.status != "completed" or not st.output_video_path:
        raise HTTPException(status_code=409, detail="Video not ready")
    return FileResponse(st.output_video_path, media_type="video/mp4", filename=f"{project_id}.mp4")


@app.get("/api/projects/{project_id}/subtitles")
def subtitles(project_id: str):
    st = PROJECTS.get(project_id)
    if not st or not st.output_video_path:
        raise HTTPException(status_code=404, detail="Not ready")
    srt = Path(st.output_video_path).parent / "subtitles.srt"
    return FileResponse(str(srt), media_type="text/plain", filename=f"{project_id}.srt")
