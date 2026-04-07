# BTS - Interview Translation

Dubbed Korean interview to English using XSlate pipeline.

## Source
- **Video**: https://youtu.be/KA6OilIOjcI
- **Duration**: ~12 minutes
- **Speakers**: 4 detected (grouped from 7 members)
- **Target Language**: English

## Pipeline Used
1. WhisperX (transcription + speaker diarization)
2. Claude API (Korean to English translation)
3. ElevenLabs (voice cloning + TTS)
4. ffmpeg (final mix)

## Output
- `dubbed_english.mp4` - Final dubbed video (3840x2160, ~238 MB)
