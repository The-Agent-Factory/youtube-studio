# YouTube Studio

AI-powered video translation and dubbing pipeline. Takes YouTube videos in any language and dubs them into English (or other languages) with individually cloned voices for each speaker.

## How It Works

```
YouTube URL --> Download --> Transcribe + ID Speakers --> Translate --> Clone Voices --> Dubbed Video
                (yt-dlp)    (WhisperX + pyannote)       (Claude)    (ElevenLabs)      (ffmpeg)
```

## Projects

| Project | Source | Status |
|---------|--------|--------|
| [BTS](projects/BTS/) | Korean interview | Done |

## Quick Start

```bash
# 1. Install dependencies
python setup.py

# 2. Add API keys to .env (see .env.example)

# 3. Run on any YouTube video
python xslate.py https://youtu.be/VIDEO_ID
python xslate.py https://youtu.be/VIDEO_ID --target-lang Spanish
```

## Required API Keys

| Key | Service | Purpose | Cost |
|-----|---------|---------|------|
| `ANTHROPIC_API_KEY` | Claude | Translation | ~$0.01/video |
| `HF_TOKEN` | Hugging Face | Speaker identification | Free |
| `ELEVENLABS_API_KEY` | ElevenLabs | Voice cloning + TTS | Free tier ~10 min/month |

## Tech Stack
- **WhisperX** - Transcription + word-level timestamps
- **pyannote** - Speaker diarization (who said what)
- **Claude Haiku** - Natural translation
- **ElevenLabs** - Voice cloning + multilingual TTS
- **ffmpeg** - Audio/video processing
