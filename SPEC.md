# ClipGen v2 — AI-Powered YouTube Shorts Pipeline

## What it does
User provides a YouTube URL → pipeline outputs multiple viral 9:16 shorts, each professionally edited from real footage with AI narration.

## Pipeline Steps

### Step 1: Fetch Transcript
- yt-dlp --write-auto-sub --sub-lang en --skip-download
- Fallback: faster-whisper on downloaded audio
- Output: full transcript with timestamps

### Step 2: LLM Scene Analysis (OpenRouter → Gemini 3.7 Flash)
- Input: full transcript
- Output: JSON plan per short containing:
  - short_index, start_time, end_time
  - rewritten_narration_script (punchy, viral version)
  - transition_type (match_cut | whip_pan | zoom_cut | fade_black | beat_drop)
  - caption_hook (one-liner for overlay text)
  - audio_beat_hint (if applicable)

### Step 3: FFmpeg Clip Extraction
- Cut real clips from source video at LLM-specified timestamps
- Apply FFmpeg-native transitions between clips
- Scale to 9:16 (1080x1920)

### Step 4: TTS Narration (Piper TTS)
- Generate audio for rewritten narration script
- Mix with original clip audio (original preserved, TTS as voiceover)

### Step 5: Composite + Captions
- FFmpeg overlay: TTS audio + original audio (with ducking)
- Add captions: Bebas Neue, white on dark background box
- Fade in/out on each clip boundary

## Tech Stack
| Component | Tool |
|-----------|------|
| Download | yt-dlp + Deno |
| Transcript | yt-dlp subtitles or faster-whisper |
| LLM | OpenRouter → google/gemini-3.7-flash |
| Clip cutting | FFmpeg |
| Transitions | FFmpeg filters (native) |
| TTS | Piper TTS (local) |
| Captions | FFmpeg drawtext + Bebas Neue |
| Visuals | Pollinations AI (B-roll images if needed) |

## Output
- Multiple 9:16 MP4 shorts per input URL
- Output dir: output/<job_id>/short_01.mp4, ...

## Audio Mode
- DEFAULT: original audio preserved, captions added
- TTS mode: original audio + TTS voiceover (user flag)
