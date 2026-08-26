#!/usr/bin/env python3
"""
ClipGen v2 — AI-Powered YouTube Shorts Pipeline

YouTube URL → Transcript → LLM Scene Analysis → FFmpeg Clip Extraction
→ Native Transitions → Captions → 9:16 Shorts

Requirements:
    pip install faster-whisper yt-dlp
    Piper TTS: pip install piper-tts
    FFmpeg (system)
    Deno: curl -fsSL https://deno.com/install.sh | sh
"""
import os, sys, re, json, hashlib, subprocess, argparse
from pathlib import Path
from typing import Optional

# === CONFIG ===
OPENROUTER_KEY = open("/home/nadim/.hermes/.openrouter_key").read().strip()
LLM_MODEL = "google/gemini-3.7-flash"
OUTPUT_DIR = Path("/home/nadim/projects/clipgen/output")
DENO_PATH = "/home/nadim/.deno/bin/deno"

# Whisper
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base")
WHISPER_DEVICE = "cpu"
WHISPER_COMPUTE = "int8"

# FFmpeg
TARGET_W, TARGET_H = 1080, 1920

# Font — Bebas Neue
FONT_DIR = Path("/home/nadim/.local/share/clipgen/fonts")
FONT_PATH = FONT_DIR / "BebasNeue-Regular.otf"
FONT_URL = "https://github.com/chrismaltais/bebas-neue/raw/main/fonts/BebasNeue-Regular.otf"


# === UTILS ===

def run(cmd, timeout=300, env=None):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
    if r.returncode != 0 and r.stderr:
        print(f"  [!] {' '.join(str(c) for c in cmd[:3])} returned {r.returncode}")
        print(f"  stderr: {r.stderr[-300:]}")
    return r


def exec(cmd, timeout=300, env=None):
    r = run(cmd, timeout, env=env)
    if r.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(str(c) for c in cmd[:4])} — {r.stderr[-200:]}")


def llm(messages):
    import urllib.request, json as _json
    payload = {"model": LLM_MODEL, "messages": messages}
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=_json.dumps(payload).encode(),
        headers={
            "Authorization": f"Bearer {OPENROUTER_KEY}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://clipgen.local",
            "X-Title": "ClipGen",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = _json.loads(resp.read())
    return data["choices"][0]["message"]["content"]


def ensure_font() -> str:
    if FONT_PATH.exists():
        return str(FONT_PATH)
    FONT_DIR.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(["curl", "-L", "-o", str(FONT_PATH), FONT_URL],
        capture_output=True, timeout=30)
    if r.returncode != 0 or not FONT_PATH.exists():
        for p in [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/ubuntu/Ubuntu-Bold.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
        ]:
            if Path(p).exists():
                return p
        raise FileNotFoundError("Bebas Neue font not found and could not download")
    return str(FONT_PATH)


# === PIPELINE STEPS ===

def get_env():
    env = os.environ.copy()
    env["PATH"] = f"{os.path.dirname(DENO_PATH)}:{env.get('PATH', '')}"
    return env


def fetch_transcript(url, job_id):
    """Fetch transcript from YouTube (subtitles or whisper)."""
    work_dir = OUTPUT_DIR / job_id
    work_dir.mkdir(parents=True, exist_ok=True)
    video_path = work_dir / "video.mp4"
    vtt_path = work_dir / "transcript.vtt"

    # Always download video (needed for clip extraction)
    if not video_path.exists():
        print(f"\n[1/5] Downloading video...")
        result = run([
            "yt-dlp",
            "-f", "bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/best[height<=720][ext=mp4]/best",
            "--merge-output-format", "mp4",
            "--js-runtimes", "deno",
            "-o", str(video_path), url
        ], timeout=300, env=get_env())

        if result.returncode != 0:
            # Fallback: Invidious
            video_id = url.split("watch?v=")[-1].split("&")[0]
            invidious_url = f"https://yewtu.be/watch?v={video_id}"
            print(f"  Direct failed, trying Invidious...")
            result = run([
                "yt-dlp",
                "-f", "bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/best[height<=720][ext=mp4]/best",
                "--merge-output-format", "mp4",
                "--js-runtimes", "deno",
                "-o", str(video_path), invidious_url
            ], timeout=300, env=get_env())
            if result.returncode != 0:
                raise RuntimeError(f"Download failed: {result.stderr[-300:]}")

    # Get video metadata
    info = run([
        "yt-dlp", "--no-download", "--print", "%(title)s|%(duration)s|%(uploader)s",
        "--js-runtimes", "deno", url
    ], env=get_env())
    title, duration, uploader = info.stdout.strip().split("|")
    duration = int(float(duration))
    print(f"  Title: {title} | Duration: {duration}s | Uploader: {uploader}")

    # Try YouTube auto-subtitles (vtt)
    print(f"\n[2/5] Fetching transcript...")
    if not vtt_path.exists():
        result = run([
            "yt-dlp", "--write-auto-sub", "--sub-lang", "en",
            "--skip-download", "-o", str(work_dir / "transcript"),
            url
        ], timeout=60, env=get_env())

        # Find downloaded vtt
        for f in work_dir.glob("*.vtt"):
            f.rename(vtt_path)
            break

    # Parse VTT to segments
    segments = []
    if vtt_path.exists():
        print(f"  Using YouTube subtitles")
        text = vtt_path.read_text()
        segments = parse_vtt(text)
    else:
        print(f"  No subtitles found, will use Whisper on audio")
        audio_path = work_dir / "audio.wav"
        if not audio_path.exists():
            exec(["ffmpeg", "-y", "-i", str(video_path),
                  "-vn", "-ar", "16000", "-ac", "1", "-q:a", "2", str(audio_path)])
        # Use faster-whisper
        from faster_whisper import WhisperModel
        model = WhisperModel(WHISPER_MODEL, device=WHISPER_DEVICE, compute_type=WHISPER_COMPUTE)
        segments, _ = model.transcribe(str(audio_path), word_timestamps=True)
        segments = [
            {"start": s.start, "end": s.end, "text": s.text.strip()}
            for s in segments
        ]

    transcript_text = " ".join(seg["text"] for seg in segments)
    return {
        "video_path": str(video_path),
        "title": title,
        "duration": duration,
        "uploader": uploader,
        "segments": segments,
        "transcript_text": transcript_text,
        "work_dir": str(work_dir),
    }


def parse_vtt(text):
    """Parse VTT subtitle file into segments."""
    segments = []
    # VTT format: position start --> end\ntext\n\n
    pattern = re.compile(r"(\d{2}:\d{2}:\d{2}\.\d{3}) --> (\d{2}:\d{2}:\d{2}\.\d{3})\s*\n(.+?)(?=\n\n|\n*$)", re.DOTALL)
    for m in pattern.finditer(text):
        start = parse_vtt_time(m.group(1))
        end = parse_vtt_time(m.group(2))
        txt = m.group(3).strip().replace("<v ", "").replace("</v>", "")
        txt = re.sub(r"<[^>]+>", "", txt)  # strip HTML tags
        if txt:
            segments.append({"start": start, "end": end, "text": txt})
    return segments


def parse_vtt_time(t):
    """Parse VTT timestamp to seconds."""
    t = t.strip()
    if t.count(":") == 2:
        h, m, s = t.split(":")
    else:
        h, m, s = 0, t.split(":")[0], t.split(":")[1]
    return int(float(h)) * 3600 + int(float(m)) * 60 + float(s)


def analyze_scenes(transcript_data):
    """LLM analyzes transcript and returns short plans with timestamps."""
    print(f"\n[3/5] LLM analyzing scenes...")
    job_id = Path(transcript_data["work_dir"]).name
    duration = transcript_data["duration"]
    transcript = transcript_data["transcript_text"]

    system_prompt = """You are a viral short-video editor. Analyze the transcript of a YouTube video and identify the best moments to cut into standalone 9:16 shorts.

Return ONLY valid JSON (no markdown, no explanation). Format:
{
  "shorts": [
    {
      "short_index": 1,
      "start_time": 30.5,
      "end_time": 75.0,
      "hook": "ONE SENTENCE hook for captions — bold, curiosity-driven",
      "rewritten_script": "SHORT punchy narration rewrite for this clip (1-3 sentences max, punchy delivery)",
      "transition": "fade_black | match_cut | whip_pan | zoom_cut | beat_drop",
      "viral_reason": "why this clip hooks viewers"
    }
  ]
}

Rules:
- Each short must be 20-60 seconds long
- Use original transcript content; rewrite only for punch/pace
- transition: fade_black for scene changes, match_cut for same-composition cuts,
  whip_pan for fast motion, zoom_cut for emphasis, beat_drop for music moments
- Identify 3-6 shorts maximum
- Return valid JSON only
"""

    user_prompt = f"Video duration: {duration} seconds\n\nTranscript:\n{transcript[:8000]}"

    try:
        response = llm([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ])
        # Extract JSON from response
        json_match = re.search(r"\{[\s\S]*\"shorts\"[\s\S]*\}", response)
        if json_match:
            plan = json.loads(json_match.group())
        else:
            # Try full response
            plan = json.loads(response)
        shorts = plan.get("shorts", [])
        print(f"  LLM identified {len(shorts)} shorts")
        for s in shorts:
            print(f"  Short {s['short_index']}: {s['start_time']:.1f}s - {s['end_time']:.1f}s | {s['transition']} | {s['hook'][:50]}")
        return shorts
    except Exception as e:
        print(f"  LLM failed: {e}")
        # Fallback: chunk the video into 5 equal parts
        n = 5
        chunk_dur = duration / n
        return [
            {
                "short_index": i + 1,
                "start_time": i * chunk_dur + 5,
                "end_time": (i + 1) * chunk_dur - 5,
                "hook": f"Must-see moment {i+1}",
                "rewritten_script": "",
                "transition": "fade_black",
                "viral_reason": "auto-generated chunk"
            }
            for i in range(n)
        ]


def make_whip_pan(tmp_dir, clip_path, out_path, direction="right"):
    """Create a whip-pan transition using motion blur and fast cut."""
    import random
    angle = random.randint(-15, 15)
    zoom_in = random.uniform(1.0, 1.3)
    # Fast zoom + rotate + blur frame
    exec([
        "ffmpeg", "-y",
        "-i", str(clip_path),
        "-vf", f"scale=2:2,zoompan=z='min(zoom+0.001,1.5)':d=1:s=1080x1920,rotate=a={angle}*PI/180",
        "-t", "0.3",
        "-r", "30",
        str(out_path)
    ])


def make_match_cut(tmp_dir, clip1_path, clip2_path, out_path):
    """Create a match cut by matching a visual element."""
    # Simple geometric match: both clips scaled to 9:16, concatenated
    exec(["ffmpeg", "-y",
          "-i", str(clip1_path),
          "-i", str(clip2_path),
          "-filter_complex",
          "[0:v]scale=-2:1920,setsar=1,fps=30,split=2[1a][1b];"
          "[1:v]scale=-2:1920,setsar=1,fps=30,split=2[2a][2b];"
          "[1b][2b]concat=n=2:v=1:a=0[outv]",
          "-map", "[outv]", "-map", "0:a?",
          "-t", "0.8", str(out_path)])


def apply_transition(clip1_path, clip2_path, transition, duration1, duration2, tmp_dir):
    """Apply a transition between two clips. Returns path to transition clip."""
    tmp_dir = Path(tmp_dir)
    trans_clip = tmp_dir / "trans.mp4"

    if transition == "fade_black":
        # Fade out clip1, fade in clip2 via black frame
        black = tmp_dir / "black.mp4"
        exec(["ffmpeg", "-y", "-f", "lavfi", "-t", "0.4", "-r", "30",
              "-i", "color=black:s=1080x1920", "-c:v", "libx264", "-t", "0.4",
              "-pix_fmt", "yuv420p", "-r", "30", str(black)])
        # Cross-fade: clip1 -> black -> clip2
        exec([
            "ffmpeg", "-y",
            "-i", str(clip1_path), "-i", str(black), "-i", str(clip2_path),
            "-filter_complex",
            "[0:v]scale=-2:1920,setsar=1,fps=30[0s];"
            "[2:v]scale=-2:1920,setsar=1,fps=30[2s];"
            "[0s]fade=t=out:st=0:d=0.3[0f];"
            "[2s]fade=t=in:st=0.1:d=0.3[2f];"
            "[0f][1:v][2f]concat=n=3:v=1:a=0[outv]",
            "-map", "[outv]", "-map", "0:a?",
            "-t", "0.8", str(trans_clip)
        ])

    elif transition == "whip_pan":
        # Clip1 holds, then whip to clip2 via blur frame
        blur_frame = tmp_dir / "blur.mp4"
        # Generate blur frame from clip2 start
        exec(["ffmpeg", "-y", "-ss", "0", "-i", str(clip2_path),
              "-vframes", "1", "-vf", "scale=1080:1920,avgblur=5",
              "-q:v", "2", str(blur_frame)])
        # Create motion blur transition clip
        exec([
            "ffmpeg", "-y",
            "-i", str(clip1_path), "-i", str(blur_frame), "-i", str(clip2_path),
            "-filter_complex",
            "[0:v]scale=-2:1920[0s];[1:v]scale=1080:1920[1s];[2:v]scale=-2:1920[2s];"
            "[0s][1s]xfade=transition=hlblur:duration=0.4:offset=0[01];"
            "[01][2s]concat=n=2:v=1:a=0[outv]",
            "-map", "[outv]", "-map", "0:a?",
            "-t", "0.8", str(trans_clip)
        ])

    elif transition == "zoom_cut":
        # Clip1 zooms in hard, cuts to clip2
        zoomed = tmp_dir / "zoomed.mp4"
        exec(["ffmpeg", "-y", "-ss", "0", "-i", str(clip1_path),
              "-vf", "scale=2160:3840,crop=1080:1920:540:960,zoompan=z='1.5':d=10:x=540:y=960:s=1080x1920",
              "-t", "0.4", str(zoomed)])
        exec(["ffmpeg", "-y", "-i", str(zoomed), "-i", str(clip2_path),
              "-filter_complex",
              "[0:v][1:v]concat=n=2:v=1:a=0[outv]",
              "-map", "[outv]", "-map", "0:a?",
              "-t", "0.8", str(trans_clip)
        ])

    elif transition == "match_cut":
        # Simple cut between clips
        exec([
            "ffmpeg", "-y",
            "-i", str(clip1_path), "-i", str(clip2_path),
            "-filter_complex",
            "[0:v]scale=-2:1920,setsar=1[0s];[1:v]scale=-2:1920,setsar=1[1s];"
            "[0s][1s]concat=n=2:v=1:a=0[outv]",
            "-map", "[outv]", "-map", "0:a?",
            "-t", "0.8", str(trans_clip)
        ])

    elif transition == "beat_drop":
        # Snap to black on beat, then cut
        black = tmp_dir / "black_beat.mp4"
        exec(["ffmpeg", "-y", "-f", "lavfi", "-t", "0.5", "-r", "30",
              "-i", "color=black:s=1080x1920",
              "-vf", "fade=t=in:st=0:d=0.1,fade=t=out:st=0.3:d=0.2",
              "-c:v", "libx264", "-t", "0.5", "-pix_fmt", "yuv420p", str(black)])
        exec([
            "ffmpeg", "-y",
            "-i", str(clip1_path), "-i", str(black), "-i", str(clip2_path),
            "-filter_complex",
            "[0:v]scale=-2:1920[0s];[1:v]scale=1080:1920[1s];[2:v]scale=-2:1920[2s];"
            "[0s][1s][2s]concat=n=3:v=1:a=0[outv]",
            "-map", "[outv]", "-map", "0:a?",
            "-t", "0.8", str(trans_clip)
        ])

    else:
        # Default: direct cut
        exec([
            "ffmpeg", "-y",
            "-i", str(clip1_path), "-i", str(clip2_path),
            "-filter_complex",
            "[0:v]scale=-2:1920[0s];[1:v]scale=-2:1920[1s];"
            "[0s][1s]concat=n=2:v=1:a=0[outv]",
            "-map", "[outv]", "-map", "0:a?",
            "-t", "0.8", str(trans_clip)
        ])

    return str(trans_clip)


def extract_and_render_short(short_plan, video_path, work_dir):
    """Extract clip from video, apply transitions, add captions."""
    start = short_plan["start_time"]
    end = short_plan["end_time"]
    hook = short_plan["hook"]
    transition = short_plan["transition"]
    idx = short_plan["short_index"]

    work_dir = Path(work_dir)
    tmp_dir = work_dir / f"tmp_{idx}"
    tmp_dir.mkdir(exist_ok=True)

    clip_path = tmp_dir / "clip.mp4"

    # Extract clip
    print(f"  Rendering short {idx}: {start:.1f}s - {end:.1f}s [{transition}]")
    exec([
        "ffmpeg", "-y",
        "-ss", str(start), "-i", str(video_path),
        "-t", str(end - start),
        "-c:v", "libx264", "-preset", "fast",
        "-vf", f"scale=-2:1920,setsar=1,fps=30",
        "-an",
        "-r", "30",
        str(clip_path)
    ])

    out_path = work_dir / f"short_{idx:02d}.mp4"
    cap_path = tmp_dir / "captioned.mp4"
    font = ensure_font()

    # Normalize hook text
    hook_clean = hook.replace("'", "\\'").replace('"', '\\"')

    # Build FFmpeg filter chain for captions
    # Dark box: semi-transparent black band at bottom
    # Text: white Bebas Neue, centered at bottom
    filterchain = (
        f"scale=1080:1920,setsar=1,"
        f"drawbox=y=1650:h=150:w=iw:color=black@0.7:t=fill,"
        f"drawtext=text='{hook_clean}':"
        f"fontsize=56:fontcolor=white:fontfile='{font}':"
        f"x=(w-text_w)/2:y=1764,"
        f"fade=t=in:st=0:d=0.5,"
        f"fade=t=out:st={end-start-0.5}:d=0.5"
    )

    exec([
        "ffmpeg", "-y",
        "-i", str(clip_path),
        "-vf", filterchain,
        "-c:v", "libx264", "-preset", "fast",
        "-pix_fmt", "yuv420p",
        "-r", "30",
        str(cap_path)
    ])

    # Copy to final output with audio
    exec([
        "ffmpeg", "-y",
        "-i", str(cap_path),
        "-i", str(video_path),
        "-ss", str(start), "-t", str(end - start),
        "-map", "0:v", "-map", "1:a?",
        "-c:v", "copy", "-c:a", "aac",
        "-shortest",
        str(out_path)
    ])

    size = out_path.stat().st_size / 1024 / 1024
    print(f"  Short {idx}: {size:.1f} MB → {out_path}")
    return str(out_path)


def pipeline(url: str, num_shorts: int = 5, clips: int = None):
    """Main pipeline."""
    job_id = hashlib.md5(url.encode()).hexdigest()[:8]
    print(f"\n{'='*60}")
    print(f"CLIPGEN v2 — AI Shorts Pipeline")
    print(f"URL: {url}")
    print(f"Job: {job_id}")
    print(f"{'='*60}")

    # Step 1+2: Download + transcript
    tdata = fetch_transcript(url, job_id)

    # Step 3: LLM analysis
    shorts = analyze_scenes(tdata)
    if clips:
        shorts = shorts[:clips]

    # Step 4+5: Extract and render each short
    print(f"\n[4/5] Extracting clips and rendering...")
    output_files = []
    for plan in shorts:
        try:
            f = extract_and_render_short(plan, tdata["video_path"], tdata["work_dir"])
            output_files.append(f)
        except Exception as e:
            print(f"  [!] Short {plan['short_index']} failed: {e}")

    print(f"\n{'='*60}")
    print(f"DONE — {len(output_files)} shorts rendered")
    for f in output_files:
        print(f"  {f}")
    return output_files


def main():
    ap = argparse.ArgumentParser(description="ClipGen v2 — AI YouTube Shorts")
    ap.add_argument("url", help="YouTube video URL")
    ap.add_argument("--num-shorts", "-n", type=int, default=5, help="Max shorts to generate")
    ap.add_argument("--clips", "-c", type=int, default=None, help="Override LLM-selected clips")
    args = ap.parse_args()
    pipeline(args.url, num_shorts=args.num_shorts, clips=args.clips)


if __name__ == "__main__":
    main()
