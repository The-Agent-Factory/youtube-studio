"""
XSlate Dashboard Server
========================
Local web server for managing dubbed video projects.

Features:
- Video player synced to segments
- View/edit translations per segment
- Assign voices per speaker
- Playback individual dubbed segments
- Regenerate segments with new voices
- Timeline view

Usage:
  python dashboard.py              # Start on port 8800
  python dashboard.py --port 9000  # Custom port
"""

import json
import os
import subprocess
import sys
from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
from urllib.parse import parse_qs, urlparse
import mimetypes

from dotenv import load_dotenv

load_dotenv()

PORT = 8800
OUTPUT_DIR = Path("./output")
PROJECT_ROOT = Path(__file__).parent


class DashboardHandler(SimpleHTTPRequestHandler):
    """Handle dashboard routes and API endpoints."""

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/" or path == "/index.html":
            self._serve_dashboard()
        elif path == "/api/segments":
            self._api_segments()
        elif path == "/api/voices":
            self._api_voices()
        elif path == "/api/mapping":
            self._api_mapping()
        elif path.startswith("/media/"):
            self._serve_media(path[7:])
        else:
            self.send_error(404)

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path
        content_length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_length).decode("utf-8") if content_length else ""

        if path == "/api/remap":
            self._api_remap(body)
        elif path == "/api/regen":
            self._api_regen(body)
        elif path == "/api/remix":
            self._api_remix()
        else:
            self.send_error(404)

    def _json_response(self, data, status=200):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(json.dumps(data, ensure_ascii=False).encode("utf-8"))

    def _serve_dashboard(self):
        html_path = PROJECT_ROOT / "dashboard.html"
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(html_path.read_bytes())

    def _serve_media(self, rel_path):
        """Serve media files from output directory."""
        file_path = OUTPUT_DIR / rel_path
        if not file_path.exists():
            self.send_error(404, f"File not found: {rel_path}")
            return

        mime_type, _ = mimetypes.guess_type(str(file_path))
        if not mime_type:
            mime_type = "application/octet-stream"

        file_size = file_path.stat().st_size

        # Handle range requests for video seeking
        range_header = self.headers.get("Range")
        if range_header:
            ranges = range_header.replace("bytes=", "").split("-")
            start = int(ranges[0])
            end = int(ranges[1]) if ranges[1] else file_size - 1
            length = end - start + 1

            self.send_response(206)
            self.send_header("Content-Type", mime_type)
            self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
            self.send_header("Content-Length", str(length))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()

            with open(file_path, "rb") as f:
                f.seek(start)
                self.wfile.write(f.read(length))
        else:
            self.send_response(200)
            self.send_header("Content-Type", mime_type)
            self.send_header("Content-Length", str(file_size))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()
            with open(file_path, "rb") as f:
                self.wfile.write(f.read())

    def _api_segments(self):
        """Return all segments with translations."""
        seg_path = OUTPUT_DIR / "segments.json"
        trans_path = OUTPUT_DIR / "translated.json"

        with open(seg_path, encoding="utf-8") as f:
            segments = json.load(f)
        with open(trans_path, encoding="utf-8") as f:
            translations = json.load(f)

        for i, (seg, trans) in enumerate(zip(segments, translations)):
            seg["translated"] = trans
            seg["index"] = i
            seg["dubbed_exists"] = (OUTPUT_DIR / "dubbed_segments" / f"seg_{i:04d}.wav").exists()

        self._json_response(segments)

    def _api_voices(self):
        """Return all available ElevenLabs voices."""
        from elevenlabs.client import ElevenLabs
        client = ElevenLabs(api_key=os.getenv("ELEVENLABS_API_KEY"))
        voices = client.voices.get_all()

        result = []
        for v in voices.voices:
            result.append({
                "voice_id": v.voice_id,
                "name": v.name,
                "category": v.category or "unknown",
                "is_cloned": "xslate" in (v.name or ""),
            })

        self._json_response(result)

    def _api_mapping(self):
        """Return current speaker → voice mapping."""
        mapping_path = OUTPUT_DIR / "voice_ids.json"
        if mapping_path.exists():
            with open(mapping_path) as f:
                mapping = json.load(f)
        else:
            mapping = {}
        self._json_response(mapping)

    def _api_remap(self, body):
        """Remap a speaker to a different voice."""
        data = json.loads(body)
        speaker = data["speaker"]
        voice_id = data["voice_id"]

        mapping_path = OUTPUT_DIR / "voice_ids.json"
        with open(mapping_path) as f:
            mapping = json.load(f)

        mapping[speaker] = voice_id

        with open(mapping_path, "w") as f:
            json.dump(mapping, f, indent=2)

        # Delete cached segments for this speaker
        seg_path = OUTPUT_DIR / "segments.json"
        with open(seg_path, encoding="utf-8") as f:
            segments = json.load(f)

        deleted = 0
        for i, seg in enumerate(segments):
            if seg["speaker"] == speaker:
                wav = OUTPUT_DIR / "dubbed_segments" / f"seg_{i:04d}.wav"
                if wav.exists():
                    wav.unlink()
                    deleted += 1

        self._json_response({"ok": True, "speaker": speaker, "voice_id": voice_id, "deleted": deleted})

    def _api_regen(self, body):
        """Regenerate a specific segment."""
        data = json.loads(body)
        index = data["index"]

        seg_path = OUTPUT_DIR / "segments.json"
        trans_path = OUTPUT_DIR / "translated.json"
        mapping_path = OUTPUT_DIR / "voice_ids.json"

        with open(seg_path, encoding="utf-8") as f:
            segments = json.load(f)
        with open(trans_path, encoding="utf-8") as f:
            translations = json.load(f)
        with open(mapping_path) as f:
            mapping = json.load(f)

        seg = segments[index]
        text = translations[index]
        voice_id = mapping.get(seg["speaker"])

        if not voice_id or not text.strip():
            self._json_response({"ok": False, "error": "No voice or translation"}, 400)
            return

        from elevenlabs.client import ElevenLabs
        from elevenlabs import VoiceSettings

        client = ElevenLabs(api_key=os.getenv("ELEVENLABS_API_KEY"))

        mp3_path = OUTPUT_DIR / "dubbed_segments" / f"seg_{index:04d}.mp3"
        wav_path = OUTPUT_DIR / "dubbed_segments" / f"seg_{index:04d}.wav"

        try:
            audio = client.text_to_speech.convert(
                voice_id=voice_id,
                text=text,
                model_id="eleven_multilingual_v2",
                voice_settings=VoiceSettings(stability=0.5, similarity_boost=0.75, style=0.3),
            )
            with open(str(mp3_path), "wb") as f:
                for chunk in audio:
                    f.write(chunk)

            subprocess.run([
                "ffmpeg", "-y", "-i", str(mp3_path),
                "-ar", "22050", "-ac", "1", str(wav_path),
            ], check=True, capture_output=True)
            mp3_path.unlink()

            self._json_response({"ok": True, "index": index})
        except Exception as e:
            self._json_response({"ok": False, "error": str(e)[:200]}, 500)

    def _api_remix(self):
        """Rebuild final video with background audio."""
        try:
            from pydub import AudioSegment

            segments_path = OUTPUT_DIR / "segments.json"
            with open(segments_path, encoding="utf-8") as f:
                segments = json.load(f)

            original_audio = AudioSegment.from_wav(str(OUTPUT_DIR / "source" / "audio.wav"))
            total_duration_ms = len(original_audio)

            # Check for separated background audio (multiple possible paths)
            bg_path = OUTPUT_DIR / "separated" / "no_vocals.wav"
            if not bg_path.exists():
                bg_path = OUTPUT_DIR / "separated" / "htdemucs" / "audio" / "no_vocals.wav"
            if bg_path.exists():
                background = AudioSegment.from_wav(str(bg_path))
                # Resample to match
                background = background.set_frame_rate(22050).set_channels(1)
            else:
                background = AudioSegment.silent(duration=total_duration_ms, frame_rate=22050)

            # Overlay dubbed segments onto background
            full_track = background[:total_duration_ms]
            # Pad if background is shorter
            if len(full_track) < total_duration_ms:
                full_track = full_track + AudioSegment.silent(
                    duration=total_duration_ms - len(full_track), frame_rate=22050
                )

            for i, seg in enumerate(segments):
                wav_path = OUTPUT_DIR / "dubbed_segments" / f"seg_{i:04d}.wav"
                if not wav_path.exists():
                    continue
                chunk = AudioSegment.from_wav(str(wav_path))
                position_ms = int(seg["start"] * 1000)
                full_track = full_track.overlay(chunk, position=position_ms)

            assembled = OUTPUT_DIR / "assembled_audio.wav"
            full_track.export(str(assembled), format="wav")

            output_path = OUTPUT_DIR / "dubbed_english.mp4"
            subprocess.run([
                "ffmpeg", "-y",
                "-i", str(OUTPUT_DIR / "source" / "video.mp4"),
                "-i", str(assembled),
                "-c:v", "copy", "-map", "0:v:0", "-map", "1:a:0",
                "-shortest", str(output_path),
            ], check=True, capture_output=True)

            size_mb = output_path.stat().st_size / (1024 * 1024)
            has_bg = bg_path.exists()
            self._json_response({
                "ok": True,
                "output": str(output_path),
                "size_mb": round(size_mb, 1),
                "has_background_audio": has_bg,
            })
        except Exception as e:
            self._json_response({"ok": False, "error": str(e)[:300]}, 500)

    def log_message(self, format, *args):
        """Suppress default request logging."""
        pass


def main():
    import click

    @click.command()
    @click.option("--port", "-p", default=PORT, help="Port number")
    def serve(port):
        server = HTTPServer(("0.0.0.0", port), DashboardHandler)
        print(f"\n  XSlate Dashboard running at http://localhost:{port}\n")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down.")
            server.shutdown()

    serve()


if __name__ == "__main__":
    main()
