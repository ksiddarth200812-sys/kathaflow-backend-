import asyncio
import json
import math
import os
import re
import struct
import subprocess
import threading
import time
import urllib.parse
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


def _normalize_lang(lang: str) -> str:
    l = (lang or "en").lower()
    if "te" in l or "తెలుగు" in l or "telugu" in l:
        return "te"
    if "bi" in l or "mix" in l:
        return "bi"
    return "en"


def _voice_for_lang(lang: str) -> str:
    return "te-IN-ShrutiNeural" if lang == "te" else "en-US-AriaNeural"


def _set_status(proj: Dict[str, Any], pct: int, step_text: str, status: Optional[str] = None):
    proj["progress"] = pct
    proj["progress_pct"] = pct
    proj["percent"] = pct
    proj["current_step"] = step_text
    proj["stage"] = step_text
    proj["message"] = step_text
    if status:
        proj["status"] = status


def _extract_json_object_or_array(text: str):
    text = (text or "").strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    m = re.search(r"(\[.*\]|\{.*\})", text, flags=re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def _generate_scenes_with_gemini(
    story_prompt: str,
    lang: str,
    style: str,
    mood: str,
    scene_count: int,
    include_song: bool,
    proj: Dict[str, Any],
) -> List[Dict[str, Any]]:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        proj["logs"].append("GEMINI_API_KEY missing in Render Environment!")
        return _fallback_scenes(story_prompt, lang, style, scene_count, include_song)

    lang_instruction = (
        "Write every 'narration' field strictly in natural, emotional Telugu script (తెలుగు). Keep 'image_prompt' in English."
        if lang == "te"
        else "Write 'narration' in natural Telugu + English mix. Keep 'image_prompt' in English."
        if lang == "bi"
        else "Write both 'narration' and 'image_prompt' in vivid English."
    )
    song_note = (
        f"Make scenes {scene_count // 3} and {(2 * scene_count) // 3} poetic song chorus moments (is_chorus: true)."
        if include_song
        else "Set is_chorus: false for all scenes."
    )

    prompt = (
        f"Write a rich, continuous {scene_count}-scene animated story based on: {story_prompt}\n"
        f"Visual style: {style}. Mood: {mood}.\n"
        f"{lang_instruction} {song_note}\n"
        "Every single scene MUST advance the plot with DIFFERENT events, emotions, and visuals. Never repeat sentences.\n"
        "Define a consistent main character description and include it briefly in each 'image_prompt' so all images look like the same movie.\n"
        f"Return ONLY valid JSON: an array of exactly {scene_count} objects with keys:\n"
        '[{"index": 1, "narration": "1-2 short spoken sentences (~8s)", "image_prompt": "Detailed cinematic English visual prompt with consistent character description, lighting, camera angle", "is_chorus": false}]'
    )

    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.9,
            "maxOutputTokens": 8192,
            "responseMimeType": "application/json",
        },
    }

    last_err = ""
    for model in ("gemini-2.5-flash", "gemini-2.0-flash"):
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        try:
            with httpx.Client(timeout=60.0) as client:
                r = client.post(url, json=payload)
                if r.status_code != 200:
                    last_err = f"{model} HTTP {r.status_code}: {r.text[:160]}"
                    continue
                body = r.json()
                raw_text = body["candidates"][0]["content"]["parts"][0]["text"]
                parsed = _extract_json_object_or_array(raw_text)
                if isinstance(parsed, dict) and "scenes" in parsed:
                    parsed = parsed["scenes"]
                if isinstance(parsed, list) and len(parsed) >= 3:
                    out = []
                    for i in range(scene_count):
                        item = parsed[i] if i < len(parsed) else parsed[-1]
                        out.append(
                            {
                                "index": i + 1,
                                "narration": str(item.get("narration") or story_prompt).strip()[:240],
                                "image_prompt": str(item.get("image_prompt") or f"{style}, {story_prompt}, scene {i+1}").strip()[:350],
                                "is_chorus": bool(item.get("is_chorus", False)),
                            }
                        )
                    proj["logs"].append(f"Story Architect created {scene_count} unique scenes via {model}.")
                    return out
                last_err = f"{model} returned invalid JSON structure"
        except Exception as e:
            last_err = f"{model} error: {e}"

    proj["logs"].append(f"Gemini fallback triggered ({last_err}).")
    return _fallback_scenes(story_prompt, lang, style, scene_count, include_song)


def _fallback_scenes(story_prompt: str, lang: str, style: str, scene_count: int, include_song: bool) -> List[Dict[str, Any]]:
    chorus_idx = {scene_count // 3, (2 * scene_count) // 3} if include_song else set()
    scenes = []
    for i in range(1, scene_count + 1):
        is_chorus = i in chorus_idx
        if lang == "te":
            text = f"దృశ్యం {i}: {story_prompt}" if i == 1 else f"దృశ్యం {i}: కథలో కొత్త మలుపు తిరుగుతుంది, వెలుగు దారి చూపిస్తుంది."
        else:
            text = f"Scene {i}: {story_prompt}" if i == 1 else f"Scene {i}: A new turning point reveals glowing wonders ahead."
        scenes.append(
            {
                "index": i,
                "narration": text,
                "image_prompt": f"{style}, cinematic scene {i}, {story_prompt}, dramatic lighting, ultra detailed, wide shot",
                "is_chorus": is_chorus,
            }
        )
    return scenes


def _render_fallback_image(path: Path, idx: int, total_scenes: int, mood: str, is_chorus: bool):
    w, h = 1280, 720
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

    img = Image.new("RGB", (w, h), top)
    draw = ImageDraw.Draw(img)
    for y in range(0, h, 4):
        t = y / h
        draw.rectangle(
            [0, y, w, y + 4],
            fill=(
                int(top[0] + (bot[0] - top[0]) * t),
                int(top[1] + (bot[1] - top[1]) * t),
                int(top[2] + (bot[2] - top[2]) * t),
            ),
        )
    cx = int(w * (0.2 + 0.6 * ((idx - 1) / max(total_scenes - 1, 1))))
    cy = int(h * 0.36)
    glow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    for rad in range(180, 15, -20):
        gd.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=(*accent, 55))
    img = Image.alpha_composite(img.convert("RGBA"), glow.filter(ImageFilter.GaussianBlur(18))).convert("RGB")
    img.save(path, format="JPEG", quality=88)


def _fetch_ai_scene_image(path: Path, scene: Dict[str, Any], total_scenes: int, style: str, mood: str, base_seed: int):
    raw_prompt = f"{scene['image_prompt']}, {style} art style, {mood} mood, cinematic lighting, no text, no watermark"
    encoded = urllib.parse.quote(raw_prompt[:380], safe="")
    seed = base_seed + (scene["index"] * 17)
    url = f"https://image.pollinations.ai/prompt/{encoded}?width=1280&height=720&nologo=true&seed={seed}"

    for _ in range(2):
        try:
            with httpx.Client(timeout=28.0, follow_redirects=True) as client:
                r = client.get(url)
                if r.status_code == 200 and len(r.content) > 10000:
                    path.write_bytes(r.content)
                    # Normalize to clean RGB JPEG 1280x720 for FFmpeg stability
                    im = Image.open(path).convert("RGB").resize((1280, 720))
                    im.save(path, format="JPEG", quality=88)
                    return True
        except Exception:
            time.sleep(1.0)

    _render_fallback_image(path, scene["index"], total_scenes, mood, scene.get("is_chorus", False))
    return False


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
                sample = int(max(-1.0, min(1.0, val * 0.07 * lfo)) * 32767)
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
        base_seed = abs(hash(story)) % 100000

        _set_status(proj, 8, "Writing unique story scenes with Gemini AI...")
        scenes = _generate_scenes_with_gemini(story, lang, req.style, req.mood, scene_count, req.get_include_song(), proj)

        srt_lines = []
        for s in scenes:
            start = (s["index"] - 1) * scene_dur
            end = s["index"] * scene_dur - 0.2
            srt_lines.append(f"{s['index']}\n{_format_srt_time(start)} --> {_format_srt_time(end)}\n{s['narration']}\n")
        final_srt.write_text("\n".join(srt_lines), encoding="utf-8")

        _set_status(proj, 22, "Generating AI artwork for scenes...")
        ai_hits = 0
        clip_files = []
        for i, s in enumerate(scenes):
            img_path = work_dir / f"scene_{s['index']:03d}.jpg"
            clip_path = work_dir / f"clip_{s['index']:03d}.mp4"
            if _fetch_ai_scene_image(img_path, s, scene_count, req.style, req.mood, base_seed):
                ai_hits += 1

            # Gentle Ken Burns zoom per scene (low RAM)
            zoom_expr = "min(zoom+0.0012,1.15)" if (i % 2 == 0) else "if(eq(on,1),1.15,max(1.0,zoom-0.0012))"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-loop", "1", "-i", str(img_path),
                    "-vf", f"zoompan=z='{zoom_expr}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={scene_dur*12}:s=1280x720:fps=12,format=yuv420p",
                    "-t", str(scene_dur),
                    "-c:v", "libx264", "-preset", "ultrafast", "-crf", "26",
                    "-an", str(clip_path),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
            )
            clip_files.append(clip_path)
            _set_status(proj, 22 + int(40 * (i + 1) / scene_count), f"Rendering AI scene {i + 1}/{scene_count}...")

        proj["logs"].append(f"Art Director generated {ai_hits}/{scene_count} AI images.")

        _set_status(proj, 65, "Generating Telugu/English voiceover...")
        voice_files = [_build_voice_clip(s, voice, scene_dur, work_dir) for s in scenes]
        voice_list = work_dir / "voices.txt"
        voice_list.write_text("\n".join(f"file '{p}'" for p in voice_files), encoding="utf-8")
        full_voice = work_dir / "full_voice.wav"
        subprocess.run(
            ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(voice_list), "-c", "copy", str(full_voice)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )

        _set_status(proj, 80, "Mixing background music & voiceover...")
        bgm_wav = work_dir / "bgm.wav"
        _write_ambient_pad_wav(bgm_wav, total_dur, req.mood)
        mixed_m4a = work_dir / "mixed.m4a"
        subprocess.run(
            [
                "ffmpeg", "-y",
                "-i", str(full_voice),
                "-i", str(bgm_wav),
                "-filter_complex", "[0:a]volume=1.35[v];[1:a]volume=0.5[m];[v][m]amix=inputs=2:duration=first[a]",
                "-map", "[a]",
                "-c:a", "aac", "-b:a", "96k",
                str(mixed_m4a),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )

        _set_status(proj, 90, "Stitching final video with Telugu subtitles...")
        clip_list = work_dir / "clips.txt"
        clip_list.write_text("\n".join(f"file '{p}'" for p in clip_files), encoding="utf-8")
        raw_video = work_dir / "raw_video.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(clip_list), "-c", "copy", str(raw_video)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )

        srt_escaped = str(final_srt).replace("\\", "\\\\").replace(":", "\\:")
        sub_style = "FontName=Noto Sans Telugu,FontSize=24,PrimaryColour=&H00FFFFFF,OutlineColour=&H00101020,Outline=2,Shadow=1,Alignment=2,MarginV=36"
        subprocess.run(
            [
                "ffmpeg", "-y",
                "-i", str(raw_video),
                "-i", str(mixed_m4a),
                "-vf", f"subtitles='{srt_escaped}':force_style='{sub_style}'",
                "-c:v", "libx264", "-preset", "ultrafast", "-crf", "26",
                "-c:a", "copy",
                "-shortest",
                str(final_mp4),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )

        proj["video_file"] = final_mp4.name
        proj["logs"].append(f"FFmpeg finished {final_mp4.name}")
        _set_status(proj, 100, f"Ready! {total_dur}s MP4 rendered.", status="completed")
    except Exception as e:
        proj["logs"].append(f"Pipeline error: {e}")
        _set_status(proj, 100, f"Error: {e}", status="failed")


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
        "progress_pct": 5,
        "percent": 5,
        "current_step": "Starting pipeline...",
        "stage": "Starting pipeline...",
        "message": "Starting pipeline...",
        "logs": ["Job queued on KathaFlow Render backend."],
        "download_url": f"/api/projects/{project_id}/download",
        "subtitles_url": f"/api/projects/{project_id}/subtitles",
        "created_at": time.time(),
    }
    threading.Thread(target=_run_pipeline, args=(project_id, req), daemon=True).start()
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
