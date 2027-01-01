import asyncio
import json
import math
import os
import re
import struct
import subprocess
import threading
import time
import uuid
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional

import edge_tts
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from PIL import Image, ImageDraw, ImageFilter

app = FastAPI(title="KathaFlow AI Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

OUTPUT_DIR = Path("/tmp/kathaflow_outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PROJECTS: Dict[str, Dict[str, Any]] = {}


class ProjectRequest(BaseModel):
    prompt: Optional[str] = None
    story: Optional[str] = None
    story_prompt: Optional[str] = None
    language: str = "te"
    style: str = "3D Stylized"
    mood: str = "Emotional"
    duration_seconds: int = Field(default=300, ge=30, le=600)
    include_song: bool = True
    include_chorus: Optional[bool] = None

    def get_prompt(self) -> str:
        return (self.prompt or self.story or self.story_prompt or "A magical story.").strip()

    def get_include_song(self) -> bool:
        if self.include_chorus is not None:
            return self.include_chorus
        return self.include_song


def _mood_palette(mood: str, is_chorus: bool = False):
    m = (mood or "").lower()
    if "epic" in m:
        top, bot, accent = (14, 22, 48), (62, 24, 34), (255, 196, 84)
    elif "energetic" in m:
        top, bot, accent = (18, 12, 44), (92, 24, 88), (0, 232, 255)
    elif "dreamy" in m:
        top, bot, accent = (16, 20, 56), (44, 64, 118), (190, 165, 255)
    else:
        top, bot, accent = (12, 22, 42), (38, 28, 58), (255, 178, 102)
    if is_chorus:
        accent = (255, 220, 110)
    return top, bot, accent


def _normalize_lang(lang: str) -> str:
    l = (lang or "en").lower()
    if "te" in l or "తెలుగు" in l or "telugu" in l:
        return "te"
    if "bi" in l or "mix" in l:
        return "bi"
    return "en"


def _voice_for_lang(lang: str) -> str:
    if lang == "te":
        return "te-IN-ShrutiNeural"
    return "en-US-AriaNeural"


def _extract_json_array(text: str) -> Optional[List[Dict[str, Any]]]:
    try:
        data = json.loads(text)
        if isinstance(data, list):
            return data
    except Exception:
        pass
    m = re.search(r"\[.*\]", text, flags=re.S)
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
        return data if isinstance(data, list) else None
    except Exception:
        return None


def _generate_scenes_with_gemini(
    story_prompt: str, lang: str, style: str, mood: str, scene_count: int, include_song: bool
) -> List[Dict[str, Any]]:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return _fallback_scenes(story_prompt, lang, scene_count, include_song)

    lang_instruction = (
        "Write all narration lines strictly in natural Telugu script (తెలుగు)."
        if lang == "te"
        else "Write all narration lines in natural bilingual English + Telugu mix."
        if lang == "bi"
        else "Write all narration lines in vivid, natural English."
    )
    song_note = (
        f"Mark scenes around {scene_count // 3} and {(2 * scene_count) // 3} as is_chorus: true with poetic sung-style lyrics."
        if include_song
        else "Set is_chorus: false for all scenes."
    )

    system_prompt = (
        f"Create exactly {scene_count} sequential story scenes for a {scene_count * 10}-second animated story video. "
        f"Style: {style}. Mood: {mood}. Story idea: {story_prompt}\n"
        f"{lang_instruction} {song_note}\n"
        "Return ONLY a valid JSON array of objects, each with keys: "
        '{"index": 1, "title": "Short English title", "narration": "1-2 short spoken sentences fitting ~8 seconds", "is_chorus": false}'
    )

    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
    payload = {
        "contents": [{"parts": [{"text": system_prompt}]}],
        "generationConfig": {"temperature": 0.85, "maxOutputTokens": 4096},
    }

    try:
        with httpx.Client(timeout=45.0) as client:
            r = client.post(url, json=payload)
            r.raise_for_status()
            body = r.json()
            raw_text = body["candidates"][0]["content"]["parts"][0]["text"]
            parsed = _extract_json_array(raw_text)
            if parsed and len(parsed) >= 5:
                out = []
                for i in range(scene_count):
                    item = parsed[i] if i < len(parsed) else parsed[-1]
                    out.append(
                        {
                            "index": i + 1,
                            "title": str(item.get("title") or f"Scene {i + 1}")[:48],
                            "narration": str(item.get("narration") or story_prompt)[:240],
                            "is_chorus": bool(item.get("is_chorus", False)),
                        }
                    )
                return out
    except Exception:
        pass

    return _fallback_scenes(story_prompt, lang, scene_count, include_song)


def _fallback_scenes(story_prompt: str, lang: str, scene_count: int, include_song: bool) -> List[Dict[str, Any]]:
    chorus_idx = {scene_count // 3, (2 * scene_count) // 3} if include_song else set()
    scenes = []
    for i in range(1, scene_count + 1):
        is_chorus = i in chorus_idx
        if lang == "te":
            text = (
                f"దృశ్యం {i}: సంగీతం వెలుగుని నింపుతుంది, ఆకాశంలో ఆశలు ఎగురుతాయి."
                if is_chorus
                else f"దృశ్యం {i}: {story_prompt}"
                if i == 1
                else f"దృశ్యం {i}: ప్రయాణం ముందుకు సాగుతుంది, కొత్త రహస్యాలు బయటపడతాయి."
            )
        else:
            text = (
                f"Scene {i}: Music fills the night sky as hope rises like a glowing lantern."
                if is_chorus
                else f"Scene {i}: {story_prompt}"
                if i == 1
                else f"Scene {i}: The journey continues forward as ancient secrets awaken."
            )
        scenes.append(
            {
                "index": i,
                "title": f"Chorus {i}" if is_chorus else f"Scene {i}",
                "narration": text,
                "is_chorus": is_chorus,
            }
        )
    return scenes


def _render_scene_image(path: Path, scene: Dict[str, Any], total_scenes: int, mood: str):
    w, h = 1280, 720
    idx = scene["index"]
    is_chorus = scene.get("is_chorus", False)
    top, bot, accent = _mood_palette(mood, is_chorus)

    img = Image.new("RGB", (w, h), top)
    draw = ImageDraw.Draw(img)

    for y in range(0, h, 4):
        t = y / h
        r = int(top[0] + (bot[0] - top[0]) * t)
        g = int(top[1] + (bot[1] - top[1]) * t)
        b = int(top[2] + (bot[2] - top[2]) * t)
        draw.rectangle([0, y, w, y + 4], fill=(r, g, b))

    cx = int(w * (0.2 + 0.6 * ((idx - 1) / max(total_scenes - 1, 1))))
    cy = int(h * (0.34 + 0.08 * math.sin(idx * 0.7)))
    glow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    max_r = 210 if is_chorus else 150
    for rad in range(max_r, 15, -18):
        alpha = int(12 + (max_r - rad) * 0.35)
        gd.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=(*accent, min(alpha, 120)))
    glow = glow.filter(ImageFilter.GaussianBlur(18))
    img = Image.alpha_composite(img.convert("RGBA"), glow).convert("RGB")
    draw = ImageDraw.Draw(img)

    for s in range(36):
        sx = (idx * 97 + s * 173) % w
        sy = (idx * 53 + s * 89) % int(h * 0.68)
        sr = 1 if s % 3 else 2
        draw.ellipse([sx - sr, sy - sr, sx + sr, sy + sr], fill=(235, 240, 255))

    for layer, (base_y, amp, col) in enumerate(
        [(520, 38, (22, 24, 42)), (575, 28, (14, 16, 30)), (630, 18, (8, 10, 20))]
    ):
        pts = [(0, h)]
        for x in range(0, w + 40, 40):
            yy = base_y + int(amp * math.sin(x * 0.004 + idx * 0.45 + layer * 1.4))
            pts.append((x, yy))
        pts.append((w, h))
        draw.polygon(pts, fill=col)

    img.save(path, format="JPEG", quality=88)


def _write_ambient_pad_wav(path: Path, duration_s: int, mood: str):
    sr = 16000
    m = (mood or "").lower()
    if "epic" in m:
        freqs = (110.0, 164.81, 220.0)
    elif "energetic" in m:
        freqs = (146.83, 220.0, 293.66)
    elif "dreamy" in m:
        freqs = (130.81, 196.0, 246.94)
    else:
        freqs = (110.0, 130.81, 164.81)

    with wave.open(str(path), "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        chunk = 16000
        total = duration_s * sr
        for offset in range(0, total, chunk):
            n = min(chunk, total - offset)
            frames = bytearray()
            for i in range(n):
                t = (offset + i) / sr
                lfo = 0.72 + 0.28 * math.sin(2 * math.pi * 0.12 * t)
                val = sum(math.sin(2 * math.pi * f * t) for f in freqs) / len(freqs)
                sample = int(max(-1.0, min(1.0, val * 0.08 * lfo)) * 32767)
                frames.extend(struct.pack("<h", sample))
            wf.writeframes(bytes(frames))


def _format_srt_time(seconds: float) -> str:
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


async def _tts_save(text: str, voice: str, out_mp3: Path):
    communicate = edge_tts.Communicate(text=text, voice=voice, rate="-4%")
    await communicate.save(str(out_mp3))


def _build_voice_clip(scene: Dict[str, Any], voice: str, scene_dur: int, work_dir: Path) -> Path:
    idx = scene["index"]
    raw_mp3 = work_dir / f"voice_{idx:03d}.mp3"
    padded_wav = work_dir / f"voice_{idx:03d}.wav"

    try:
        asyncio.run(_tts_save(scene["narration"], voice, raw_mp3))
        if raw_mp3.exists() and raw_mp3.stat().st_size > 200:
            subprocess.run(
                [
                    "ffmpeg", "-y", "-i", str(raw_mp3),
                    "-af", f"apad=whole_dur={scene_dur}",
                    "-t", str(scene_dur),
                    "-ar", "16000", "-ac", "1",
                    str(padded_wav),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
            )
            return padded_wav
    except Exception:
        pass

    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono",
            "-t", str(scene_dur), str(padded_wav),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )
    return padded_wav


def _run_pipeline(project_id: str, req: ProjectRequest):
    proj = PROJECTS[project_id]
    work_dir = OUTPUT_DIR / project_id
    work_dir.mkdir(parents=True, exist_ok=True)
    final_mp4 = OUTPUT_DIR / f"{project_id}_final.mp4"
    final_srt = OUTPUT_DIR / f"{project_id}.srt"

    try:
        story = req.get_prompt()
        lang = _normalize_lang(req.language)
        total_dur = max(30, min(600, req.duration_seconds))
        scene_dur = 10
        scene_count = max(3, total_dur // scene_dur)
        total_dur = scene_count * scene_dur
        voice = _voice_for_lang(lang)

        proj["progress"] = 10
        proj["current_step"] = "Writing story script & lyrics..."
        scenes = _generate_scenes_with_gemini(story, lang, req.style, req.mood, scene_count, req.get_include_song())
        has_gemini = bool(os.getenv("GEMINI_API_KEY", "").strip())
        proj["logs"].append(
            f"Story Architect created {scene_count} scenes ({total_dur}s) via {'Gemini AI' if has_gemini else 'local fallback'}."
        )

        srt_lines = []
        for s in scenes:
            start = (s["index"] - 1) * scene_dur
            end = s["index"] * scene_dur - 0.2
            srt_lines.append(f"{s['index']}\n{_format_srt_time(start)} --> {_format_srt_time(end)}\n{s['narration']}\n")
        final_srt.write_text("\n".join(srt_lines), encoding="utf-8")

        proj["progress"] = 28
        proj["current_step"] = "Generating voiceover narration..."
        voice_files = []
        for s in scenes:
            vf = _build_voice_clip(s, voice, scene_dur, work_dir)
            voice_files.append(vf)
        voice_list = work_dir / "voices.txt"
        voice_list.write_text("\n".join(f"file '{p}'" for p in voice_files), encoding="utf-8")
        full_voice = work_dir / "full_voice.wav"
        subprocess.run(
            ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(voice_list), "-c", "copy", str(full_voice)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        proj["logs"].append(f"Voice Director synthesized {voice} narration.")

        proj["progress"] = 50
        proj["current_step"] = "Composing background music bed..."
        bgm_wav = work_dir / "bgm.wav"
        _write_ambient_pad_wav(bgm_wav, total_dur, req.mood)
        mixed_wav = work_dir / "mixed.m4a"
        subprocess.run(
            [
                "ffmpeg", "-y",
                "-i", str(full_voice),
                "-i", str(bgm_wav),
                "-filter_complex", "[0:a]volume=1.35[v];[1:a]volume=0.55[m];[v][m]amix=inputs=2:duration=first[a]",
                "-map", "[a]",
                "-c:a", "aac", "-b:a", "96k",
                str(mixed_wav),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        proj["logs"].append(f"Music Director mixed {total_dur}s soundtrack + voiceover.")

        proj["progress"] = 72
        proj["current_step"] = "Rendering scene frames & Telugu subtitles..."
        img_entries = []
        for s in scenes:
            img_path = work_dir / f"scene_{s['index']:03d}.jpg"
            _render_scene_image(img_path, s, scene_count, req.mood)
            img_entries.append(f"file '{img_path}'\nduration {scene_dur}")
        img_entries.append(f"file '{work_dir / f'scene_{scene_count:03d}.jpg'}'")
        img_list = work_dir / "images.txt"
        img_list.write_text("\n".join(img_entries), encoding="utf-8")

        srt_escaped = str(final_srt).replace("\\", "\\\\").replace(":", "\\:")
        sub_style = "FontName=Noto Sans Telugu,FontSize=24,PrimaryColour=&H00FFFFFF,OutlineColour=&H00101020,Outline=2,Shadow=1,Alignment=2,MarginV=36"

        subprocess.run(
            [
                "ffmpeg", "-y",
                "-f", "concat", "-safe", "0", "-i", str(img_list),
                "-i", str(mixed_wav),
                "-vf", f"fps=12,format=yuv420p,subtitles='{srt_escaped}':force_style='{sub_style}'",
                "-c:v", "libx264", "-preset", "ultrafast", "-tune", "stillimage", "-crf", "26",
                "-c:a", "copy",
                "-shortest",
                str(final_mp4),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )

        proj["progress"] = 100
        proj["status"] = "completed"
        proj["current_step"] = f"Ready! {total_dur}s MP4 rendered."
        proj["video_file"] = final_mp4.name
        proj["logs"].append(f"FFmpeg finished {final_mp4.name}")
    except Exception as e:
        proj["status"] = "failed"
        proj["current_step"] = f"Error: {e}"
        proj["logs"].append(f"Pipeline error: {e}")


@app.get("/health")
def health():
    return {"status": "ok", "gemini_configured": bool(os.getenv("GEMINI_API_KEY", "").strip())}


@app.post("/api/projects", status_code=202)
def create_project(req: ProjectRequest):
    project_id = f"kf_{uuid.uuid4().hex[:10]}"
    PROJECTS[project_id] = {
        "id": project_id,
        "project_id": project_id,
        "status": "running",
        "progress": 5,
        "current_step": "Starting pipeline...",
        "logs": ["Job queued on KathaFlow Render backend."],
        "download_url": f"/api/projects/{project_id}/download",
        "subtitles_url": f"/api/projects/{project_id}/subtitles",
        "created_at": time.time(),
    }
    t = threading.Thread(target=_run_pipeline, args=(project_id, req), daemon=True)
    t.start()
    return PROJECTS[project_id]


@app.get("/api/projects/{project_id}")
def get_project(project_id: str):
    proj = PROJECTS.get(project_id)
    if not proj:
        raise HTTPException(status_code=404, detail="Project not found")
    return proj


@app.get("/api/projects/{project_id}/download")
def download_video(project_id: str):
    final_mp4 = OUTPUT_DIR / f"{project_id}_final.mp4"
    if not final_mp4.exists():
        raise HTTPException(status_code=404, detail="Video not ready")
    return FileResponse(final_mp4, media_type="video/mp4", filename=final_mp4.name)


@app.get("/api/projects/{project_id}/subtitles")
def download_subtitles(project_id: str):
    final_srt = OUTPUT_DIR / f"{project_id}.srt"
    if not final_srt.exists():
        raise HTTPException(status_code=404, detail="Subtitles not ready")
    return FileResponse(final_srt, media_type="application/x-subrip", filename=final_srt.name)
