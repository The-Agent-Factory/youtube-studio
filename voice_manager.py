"""
Voice Manager for XSlate
========================
Preview, remap, and regenerate voices for dubbed segments.

Usage:
  python voice_manager.py list           # Show all voices + current mapping
  python voice_manager.py preview        # Generate short previews for each speaker
  python voice_manager.py remap SPEAKER_02 <voice_id>   # Swap a voice
  python voice_manager.py regen          # Regenerate only changed segments
  python voice_manager.py regen --all    # Regenerate all segments
  python voice_manager.py remix          # Remix final video after regen
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import click
from dotenv import load_dotenv
from elevenlabs.client import ElevenLabs
from elevenlabs import VoiceSettings
from rich.console import Console
from rich.table import Table

load_dotenv()
console = Console()

OUTPUT_DIR = Path("./output")
VOICE_IDS_PATH = OUTPUT_DIR / "voice_ids.json"
SEGMENTS_PATH = OUTPUT_DIR / "segments.json"
TRANSLATED_PATH = OUTPUT_DIR / "translated.json"
DUBBED_DIR = OUTPUT_DIR / "dubbed_segments"
PREVIEWS_DIR = OUTPUT_DIR / "voice_previews"


def get_client():
    key = os.getenv("ELEVENLABS_API_KEY")
    if not key:
        console.print("[red]ELEVENLABS_API_KEY not set[/]")
        sys.exit(1)
    return ElevenLabs(api_key=key)


def load_mapping():
    if not VOICE_IDS_PATH.exists():
        console.print("[red]No voice_ids.json found. Run the pipeline first.[/]")
        sys.exit(1)
    with open(VOICE_IDS_PATH) as f:
        return json.load(f)


def load_segments():
    with open(SEGMENTS_PATH, encoding="utf-8") as f:
        segs = json.load(f)
    with open(TRANSLATED_PATH, encoding="utf-8") as f:
        translations = json.load(f)
    for seg, trans in zip(segs, translations):
        seg["translated"] = trans
    return segs


@click.group()
def cli():
    """Voice Manager - preview, remap, and regenerate dubbed voices."""
    pass


@cli.command("list")
def list_voices():
    """Show current voice mapping and all available ElevenLabs voices."""
    mapping = load_mapping()
    client = get_client()
    voices = client.voices.get_all()

    # Current mapping
    console.rule("[bold blue]Current Speaker → Voice Mapping")
    table = Table()
    table.add_column("Speaker", style="cyan")
    table.add_column("Voice ID")
    table.add_column("Status")

    # Test each voice to see if it's usable
    for speaker, voice_id in sorted(mapping.items()):
        # Find voice name
        voice_name = voice_id
        for v in voices.voices:
            if v.voice_id == voice_id:
                voice_name = f"{v.name} ({voice_id[:8]}...)"
                break
        table.add_row(speaker, voice_name, "[green]mapped[/]")

    console.print(table)

    # Available voices for remapping
    console.rule("[bold blue]Available Voices for Remapping")

    table2 = Table()
    table2.add_column("Voice ID", style="dim")
    table2.add_column("Name")
    table2.add_column("Category")

    # Show cloned voices first
    cloned = [v for v in voices.voices if "xslate" in v.name]
    others = [v for v in voices.voices if "xslate" not in v.name]

    for v in cloned:
        table2.add_row(v.voice_id, f"[cyan]{v.name}[/]", "cloned")
    for v in others[:20]:
        table2.add_row(v.voice_id, v.name, v.category or "")

    console.print(table2)
    console.print(f"\n[dim]Total: {len(cloned)} cloned + {len(others)} built-in voices[/]")


@cli.command()
def preview():
    """Generate short audio previews for each speaker's current voice."""
    mapping = load_mapping()
    segments = load_segments()
    client = get_client()

    PREVIEWS_DIR.mkdir(parents=True, exist_ok=True)

    console.rule("[bold blue]Generating Voice Previews")

    for speaker, voice_id in sorted(mapping.items()):
        preview_path = PREVIEWS_DIR / f"{speaker}_preview.mp3"

        # Find a good sample sentence from this speaker
        sample_text = None
        for seg in segments:
            if seg["speaker"] == speaker and len(seg.get("translated", "")) > 20:
                sample_text = seg["translated"][:200]
                break

        if not sample_text:
            sample_text = f"Hello, this is {speaker}. Testing voice clone quality."

        console.print(f"  {speaker}: generating preview...")
        try:
            audio = client.text_to_speech.convert(
                voice_id=voice_id,
                text=sample_text,
                model_id="eleven_multilingual_v2",
                voice_settings=VoiceSettings(stability=0.5, similarity_boost=0.75, style=0.3),
            )
            with open(preview_path, "wb") as f:
                for chunk in audio:
                    f.write(chunk)
            console.print(f"    [green]Saved: {preview_path}[/]")
        except Exception as e:
            console.print(f"    [red]FAILED: {e}[/]")
            console.print(f"    [yellow]This voice is blocked. Use 'remap' to assign a different voice.[/]")

    console.print(f"\n[green]Previews saved to {PREVIEWS_DIR}/[/]")
    console.print("[dim]Open the folder to listen and decide which voices to swap.[/]")


@cli.command()
@click.argument("speaker")
@click.argument("voice_id")
def remap(speaker, voice_id):
    """Reassign a speaker to a different voice.

    SPEAKER: e.g. SPEAKER_02
    VOICE_ID: ElevenLabs voice ID (use 'list' to see options)
    """
    mapping = load_mapping()

    if speaker not in mapping:
        console.print(f"[red]Unknown speaker: {speaker}[/]")
        console.print(f"[dim]Available: {', '.join(sorted(mapping.keys()))}[/]")
        return

    old_voice = mapping[speaker]
    mapping[speaker] = voice_id

    with open(VOICE_IDS_PATH, "w") as f:
        json.dump(mapping, f, indent=2)

    console.print(f"[green]Remapped {speaker}:[/]")
    console.print(f"  Old: {old_voice}")
    console.print(f"  New: {voice_id}")

    # Delete dubbed segments for this speaker so they regenerate
    segments = load_segments()
    deleted = 0
    for i, seg in enumerate(segments):
        if seg["speaker"] == speaker:
            seg_path = DUBBED_DIR / f"seg_{i:04d}.wav"
            if seg_path.exists():
                seg_path.unlink()
                deleted += 1

    console.print(f"  Deleted {deleted} cached segments for {speaker}")
    console.print(f"\n[yellow]Run 'python voice_manager.py regen' to regenerate.[/]")


@cli.command()
@click.option("--all", "regen_all", is_flag=True, help="Regenerate ALL segments, not just missing ones")
def regen(regen_all):
    """Regenerate dubbed audio segments (only missing/changed ones by default)."""
    mapping = load_mapping()
    segments = load_segments()
    client = get_client()

    DUBBED_DIR.mkdir(parents=True, exist_ok=True)

    console.rule("[bold blue]Regenerating Dubbed Segments")

    total = 0
    regenerated = 0
    failed = 0

    for i, seg in enumerate(segments):
        wav_path = DUBBED_DIR / f"seg_{i:04d}.wav"
        mp3_path = DUBBED_DIR / f"seg_{i:04d}.mp3"

        if wav_path.exists() and not regen_all:
            total += 1
            continue

        translated = seg.get("translated", "").strip()
        if not translated:
            # Create silence
            import numpy as np
            import soundfile as sf
            duration = seg["end"] - seg["start"]
            silence = np.zeros(int(22050 * duration), dtype=np.float32)
            sf.write(str(wav_path), silence, 22050)
            total += 1
            continue

        voice_id = mapping.get(seg["speaker"])
        if not voice_id:
            console.print(f"[yellow]No voice for {seg['speaker']}, skipping seg {i}[/]")
            continue

        try:
            audio = client.text_to_speech.convert(
                voice_id=voice_id,
                text=translated,
                model_id="eleven_multilingual_v2",
                voice_settings=VoiceSettings(stability=0.5, similarity_boost=0.75, style=0.3),
            )
            with open(str(mp3_path), "wb") as f:
                for chunk in audio:
                    f.write(chunk)

            # Convert to WAV
            subprocess.run([
                "ffmpeg", "-y", "-i", str(mp3_path),
                "-ar", "22050", "-ac", "1", str(wav_path),
            ], check=True, capture_output=True)
            mp3_path.unlink()

            # Speed adjust
            from xslate import _fit_to_duration
            target_dur = seg["end"] - seg["start"]
            _fit_to_duration(wav_path, target_dur, 1.3)

            regenerated += 1
            total += 1
            console.print(f"  [green]seg_{i:04d}[/] ({seg['speaker']}): regenerated")

        except Exception as e:
            failed += 1
            total += 1
            console.print(f"  [red]seg_{i:04d}[/] ({seg['speaker']}): FAILED - {str(e)[:80]}")

    console.print(f"\n[green]Done: {regenerated} regenerated, {failed} failed, {total} total[/]")
    if regenerated > 0:
        console.print("[yellow]Run 'python voice_manager.py remix' to rebuild the video.[/]")


@cli.command()
def remix():
    """Rebuild the final video from current dubbed segments."""
    from pydub import AudioSegment as PydubSegment

    segments = load_segments()
    video_path = OUTPUT_DIR / "source" / "video.mp4"
    audio_path = OUTPUT_DIR / "source" / "audio.wav"
    output_path = OUTPUT_DIR / "dubbed_english.mp4"

    console.rule("[bold blue]Remixing Final Video")

    original_audio = PydubSegment.from_wav(str(audio_path))
    full_track = PydubSegment.silent(duration=len(original_audio), frame_rate=22050)

    for i, seg in enumerate(segments):
        wav_path = DUBBED_DIR / f"seg_{i:04d}.wav"
        if not wav_path.exists():
            continue
        chunk = PydubSegment.from_wav(str(wav_path))
        position_ms = int(seg["start"] * 1000)
        full_track = full_track.overlay(chunk, position=position_ms)

    assembled = OUTPUT_DIR / "assembled_audio.wav"
    full_track.export(str(assembled), format="wav")

    subprocess.run([
        "ffmpeg", "-y",
        "-i", str(video_path),
        "-i", str(assembled),
        "-c:v", "copy",
        "-map", "0:v:0", "-map", "1:a:0",
        "-shortest",
        str(output_path),
    ], check=True)

    size_mb = output_path.stat().st_size / (1024 * 1024)
    console.print(f"[green bold]Done! {output_path} ({size_mb:.1f} MB)[/]")


@cli.command("open")
def open_elevenlabs():
    """Open ElevenLabs voice library in Chrome."""
    import webbrowser
    webbrowser.open("https://elevenlabs.io/app/voice-library")
    console.print("[green]Opened ElevenLabs Voice Library in browser[/]")


if __name__ == "__main__":
    cli()
