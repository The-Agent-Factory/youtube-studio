"""
K-pop XSlate - Voice Translation Pipeline
==========================================
Takes a Korean interview video and dubs it into English
with individually cloned voices for each speaker.

Pipeline:
  1. Download video (yt-dlp)
  2. Transcribe + identify speakers (WhisperX + pyannote)
  3. Translate Korean → target language (Claude API)
  4. Clone each speaker's voice + generate translated speech (ElevenLabs)
  5. Mix translated audio back onto video (ffmpeg)

Usage:
  python xslate.py https://youtu.be/KA6OilIOjcI
  python xslate.py https://youtu.be/KA6OilIOjcI --target-lang Spanish
  python xslate.py --help
"""

import os
import sys
import json
import subprocess
import tempfile
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional

import click
import numpy as np
import soundfile as sf
import torch
from dotenv import load_dotenv
from pydub import AudioSegment
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn
from rich.table import Table
from rich import print as rprint

load_dotenv()
console = Console()

# ─── Data Models ────────────────────────────────────────────────────

@dataclass
class Segment:
    """A single spoken segment with speaker, timing, and text."""
    speaker: str
    start: float
    end: float
    text: str
    translated: str = ""
    audio_path: str = ""


@dataclass
class PipelineConfig:
    """Configuration for the translation pipeline."""
    url: str
    target_lang: str = "English"
    output_dir: Path = Path("./output")
    whisper_model: str = "large-v3"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    min_speaker_sample_sec: float = 10.0
    max_speed_factor: float = 1.3  # max speedup to fit timing
    keep_background: bool = True
    num_speakers: Optional[int] = None  # Force specific number of speakers
    min_speakers: Optional[int] = None
    max_speakers: Optional[int] = None


# ─── Step 1: Download ───────────────────────────────────────────────

def download_video(config: PipelineConfig) -> tuple[Path, Path]:
    """Download video and extract audio."""
    console.rule("[bold blue]Step 1: Downloading Video")

    video_dir = config.output_dir / "source"
    video_dir.mkdir(parents=True, exist_ok=True)

    video_path = video_dir / "video.mp4"
    audio_path = video_dir / "audio.wav"

    if video_path.exists() and audio_path.exists():
        console.print("[yellow]Source files already exist, skipping download[/]")
        return video_path, audio_path

    # Download video
    console.print(f"Downloading: {config.url}")
    subprocess.run([
        "yt-dlp",
        "-f", "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
        "-o", str(video_path),
        "--merge-output-format", "mp4",
        config.url,
    ], check=True)

    # Extract audio as WAV (16kHz mono for Whisper)
    console.print("Extracting audio...")
    subprocess.run([
        "ffmpeg", "-y",
        "-i", str(video_path),
        "-ar", "16000",
        "-ac", "1",
        "-acodec", "pcm_s16le",
        str(audio_path),
    ], check=True)

    console.print("[green]✓ Download complete[/]")
    return video_path, audio_path


# ─── Step 2: Transcribe + Diarize ──────────────────────────────────

def transcribe_and_diarize(audio_path: Path, config: PipelineConfig) -> list[Segment]:
    """Transcribe audio and identify speakers using WhisperX."""
    console.rule("[bold blue]Step 2: Transcribing + Identifying Speakers")

    cache_path = config.output_dir / "segments.json"
    if cache_path.exists():
        console.print("[yellow]Cached transcription found, loading...[/]")
        with open(cache_path, encoding="utf-8") as f:
            return [Segment(**s) for s in json.load(f)]

    import whisperx

    hf_token = os.getenv("HF_TOKEN")
    if not hf_token:
        console.print("[red]ERROR: HF_TOKEN not set. Required for speaker diarization.[/]")
        console.print("See .env.example for setup instructions.")
        sys.exit(1)

    # Load and transcribe
    console.print(f"Loading Whisper {config.whisper_model} on {config.device}...")
    model = whisperx.load_model(
        config.whisper_model,
        config.device,
        compute_type="float16" if config.device == "cuda" else "int8",
        language="ko",
    )

    audio = whisperx.load_audio(str(audio_path))
    console.print("Transcribing (this may take a few minutes)...")
    result = model.transcribe(audio, batch_size=16, language="ko")

    # Align whisper output
    console.print("Aligning timestamps...")
    align_model, metadata = whisperx.load_align_model(
        language_code="ko", device=config.device
    )
    result = whisperx.align(
        result["segments"], align_model, metadata, audio, config.device,
        return_char_alignments=False,
    )

    # Speaker diarization
    console.print("Identifying speakers...")
    from whisperx.diarize import DiarizationPipeline, assign_word_speakers
    diarize_model = DiarizationPipeline(
        token=hf_token, device=config.device
    )
    diarize_kwargs = {}
    if config.num_speakers:
        diarize_kwargs["num_speakers"] = config.num_speakers
    if config.min_speakers:
        diarize_kwargs["min_speakers"] = config.min_speakers
    if config.max_speakers:
        diarize_kwargs["max_speakers"] = config.max_speakers
    diarize_segments = diarize_model(audio, **diarize_kwargs)
    result = assign_word_speakers(diarize_segments, result)

    # Build segments
    segments = []
    for seg in result["segments"]:
        speaker = seg.get("speaker", "UNKNOWN")
        segments.append(Segment(
            speaker=speaker,
            start=seg["start"],
            end=seg["end"],
            text=seg["text"].strip(),
        ))

    # Merge consecutive segments from same speaker
    merged = []
    for seg in segments:
        if merged and merged[-1].speaker == seg.speaker and (seg.start - merged[-1].end) < 1.5:
            merged[-1].end = seg.end
            merged[-1].text += " " + seg.text
        else:
            merged.append(seg)

    # Cache results
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump([asdict(s) for s in merged], f, ensure_ascii=False, indent=2)

    # Display summary
    speakers = set(s.speaker for s in merged)
    console.print(f"[green]✓ Found {len(speakers)} speakers, {len(merged)} segments[/]")

    table = Table(title="Speaker Summary")
    table.add_column("Speaker", style="cyan")
    table.add_column("Segments", justify="right")
    table.add_column("Total Time", justify="right")
    for spk in sorted(speakers):
        spk_segs = [s for s in merged if s.speaker == spk]
        total_time = sum(s.end - s.start for s in spk_segs)
        table.add_row(spk, str(len(spk_segs)), f"{total_time:.1f}s")
    console.print(table)

    return merged


# ─── Step 3: Extract Speaker Samples ───────────────────────────────

def extract_speaker_samples(
    audio_path: Path, segments: list[Segment], config: PipelineConfig
) -> dict[str, Path]:
    """Extract clean audio samples for each speaker for voice cloning."""
    console.rule("[bold blue]Step 3: Extracting Voice Samples")

    samples_dir = config.output_dir / "speaker_samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    audio = AudioSegment.from_wav(str(audio_path))
    speakers = set(s.speaker for s in segments)
    speaker_samples = {}

    for speaker in sorted(speakers):
        sample_path = samples_dir / f"{speaker}.wav"
        if sample_path.exists():
            speaker_samples[speaker] = sample_path
            continue

        # Collect segments for this speaker, longest first
        spk_segments = sorted(
            [s for s in segments if s.speaker == speaker],
            key=lambda s: s.end - s.start,
            reverse=True,
        )

        # Concatenate until we have enough audio
        combined = AudioSegment.empty()
        for seg in spk_segments:
            chunk = audio[int(seg.start * 1000):int(seg.end * 1000)]
            combined += chunk
            if len(combined) / 1000 >= config.min_speaker_sample_sec:
                break

        # Export as WAV
        combined = combined.set_frame_rate(22050).set_channels(1)
        combined.export(str(sample_path), format="wav")
        speaker_samples[speaker] = sample_path
        console.print(f"  {speaker}: {len(combined)/1000:.1f}s sample extracted")

    console.print(f"[green]✓ Extracted samples for {len(speaker_samples)} speakers[/]")
    return speaker_samples


# ─── Step 4: Translate ──────────────────────────────────────────────

def translate_segments(segments: list[Segment], config: PipelineConfig) -> list[Segment]:
    """Translate all segments using Claude API."""
    console.rule("[bold blue]Step 4: Translating to {lang}".format(lang=config.target_lang))

    cache_path = config.output_dir / "translated.json"
    if cache_path.exists():
        console.print("[yellow]Cached translation found, loading...[/]")
        with open(cache_path, encoding="utf-8") as f:
            data = json.load(f)
            for seg, translated in zip(segments, data):
                seg.translated = translated
            return segments

    import anthropic

    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        console.print("[red]ERROR: ANTHROPIC_API_KEY not set.[/]")
        sys.exit(1)

    client = anthropic.Anthropic(api_key=api_key)

    # Batch segments into chunks for efficiency
    batch_size = 20
    all_translations = []
    import time

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        console=console,
    ) as progress:
        task = progress.add_task("Translating...", total=len(segments))

        for i in range(0, len(segments), batch_size):
            batch = segments[i:i + batch_size]

            # Build translation prompt
            lines = []
            for j, seg in enumerate(batch):
                lines.append(f"{j+1}. [{seg.speaker}] {seg.text}")

            prompt = f"""Translate the following Korean interview segments into natural, conversational {config.target_lang}.

Rules:
- Keep the same numbering format in your response
- Translate naturally - this is spoken dialogue, not formal text
- Preserve the speaker's tone and personality
- Do NOT include the speaker label in your translation
- Return ONLY the numbered translations, nothing else

Segments:
{chr(10).join(lines)}"""

            # Retry with backoff for rate limits
            for attempt in range(5):
                try:
                    response = client.messages.create(
                        model="claude-haiku-4-5-20251001",
                        max_tokens=4096,
                        messages=[{"role": "user", "content": prompt}],
                    )
                    break
                except anthropic.RateLimitError:
                    wait = 2 ** attempt * 5
                    console.print(f"[yellow]Rate limited, waiting {wait}s...[/]")
                    time.sleep(wait)
            else:
                console.print("[red]ERROR: Rate limit persists after 5 retries[/]")
                sys.exit(1)

            # Parse translations
            response_text = response.content[0].text
            for line in response_text.strip().split("\n"):
                line = line.strip()
                if line and line[0].isdigit():
                    # Remove numbering prefix like "1. "
                    text = line.split(".", 1)[-1].strip()
                    all_translations.append(text)

            progress.update(task, advance=len(batch))

    # Assign translations to segments
    for seg, translation in zip(segments, all_translations):
        seg.translated = translation

    # Cache
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump([s.translated for s in segments], f, ensure_ascii=False, indent=2)

    # Show sample
    console.print("\n[bold]Sample translations:[/]")
    for seg in segments[:3]:
        console.print(f"  [cyan]{seg.speaker}[/] KO: {seg.text}")
        console.print(f"  [green]{seg.speaker}[/] EN: {seg.translated}\n")

    console.print(f"[green]✓ Translated {len(segments)} segments[/]")
    return segments


# ─── Step 5: Voice Cloning + TTS ───────────────────────────────────

def generate_dubbed_audio(
    segments: list[Segment],
    speaker_samples: dict[str, Path],
    config: PipelineConfig,
) -> Path:
    """Generate English speech for each segment using cloned voices."""
    console.rule("[bold blue]Step 5: Generating Dubbed Audio")

    dubbed_dir = config.output_dir / "dubbed_segments"
    dubbed_dir.mkdir(parents=True, exist_ok=True)

    from elevenlabs.client import ElevenLabs
    from elevenlabs import VoiceSettings

    api_key = os.getenv("ELEVENLABS_API_KEY")
    if not api_key:
        console.print("[red]ERROR: ELEVENLABS_API_KEY not set.[/]")
        console.print("Get a free key at https://elevenlabs.io (free tier = ~10 min/month)")
        sys.exit(1)

    client = ElevenLabs(api_key=api_key)

    # Clone each speaker's voice via ElevenLabs
    console.print("Cloning speaker voices...")
    speaker_voice_ids: dict[str, str] = {}

    # Check for cached voice IDs
    voice_cache_path = config.output_dir / "voice_ids.json"
    if voice_cache_path.exists():
        with open(voice_cache_path) as f:
            speaker_voice_ids = json.load(f)
        console.print(f"[yellow]Loaded {len(speaker_voice_ids)} cached voice clones[/]")
    else:
        for speaker, sample_path in speaker_samples.items():
            console.print(f"  Cloning voice for {speaker}...")
            with open(sample_path, "rb") as audio_file:
                voice = client.voices.ivc.create(
                    name=f"xslate_{speaker}",
                    files=[audio_file],
                    description=f"Cloned voice for speaker {speaker}",
                )
            speaker_voice_ids[speaker] = voice.voice_id
            console.print(f"  [green]✓ {speaker} → {voice.voice_id}[/]")

        # Cache voice IDs
        with open(voice_cache_path, "w") as f:
            json.dump(speaker_voice_ids, f, indent=2)

    # Generate speech for each segment
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        console=console,
    ) as progress:
        task = progress.add_task("Generating speech...", total=len(segments))

        for i, seg in enumerate(segments):
            seg_path = dubbed_dir / f"seg_{i:04d}.mp3"
            wav_path = dubbed_dir / f"seg_{i:04d}.wav"
            seg.audio_path = str(wav_path)

            if wav_path.exists():
                progress.update(task, advance=1)
                continue

            if not seg.translated.strip():
                # Empty segment - create silence
                silence = np.zeros(int(22050 * (seg.end - seg.start)), dtype=np.float32)
                sf.write(str(wav_path), silence, 22050)
                progress.update(task, advance=1)
                continue

            voice_id = speaker_voice_ids.get(seg.speaker)
            if not voice_id:
                console.print(f"[yellow]Warning: No voice for {seg.speaker}, using first[/]")
                voice_id = next(iter(speaker_voice_ids.values()))

            # Generate speech with cloned voice (fallback to built-in on error)
            try:
                audio_generator = client.text_to_speech.convert(
                    voice_id=voice_id,
                    text=seg.translated,
                    model_id="eleven_multilingual_v2",
                    voice_settings=VoiceSettings(
                        stability=0.5,
                        similarity_boost=0.75,
                        style=0.3,
                    ),
                )
                with open(str(seg_path), "wb") as f:
                    for chunk in audio_generator:
                        f.write(chunk)
            except Exception as e:
                if "voice_access_denied" in str(e) or "403" in str(e):
                    # Voice flagged by moderation - use a fallback built-in voice
                    fallback_voices = ["pNInz6obpgDQGcFmaJgB", "ErXwobaYiN019PkySvjV",
                                       "VR6AewLTigWG4xSOukaG", "pqHfZKP75CvOlQylNhV4"]
                    fallback_id = fallback_voices[hash(seg.speaker) % len(fallback_voices)]
                    if not hasattr(generate_dubbed_audio, '_warned_fallback'):
                        generate_dubbed_audio._warned_fallback = set()
                    if seg.speaker not in generate_dubbed_audio._warned_fallback:
                        console.print(f"[yellow]  {seg.speaker}: cloned voice blocked, using fallback voice[/]")
                        generate_dubbed_audio._warned_fallback.add(seg.speaker)
                    audio_generator = client.text_to_speech.convert(
                        voice_id=fallback_id,
                        text=seg.translated,
                        model_id="eleven_multilingual_v2",
                        voice_settings=VoiceSettings(
                            stability=0.5,
                            similarity_boost=0.75,
                            style=0.3,
                        ),
                    )
                    with open(str(seg_path), "wb") as f:
                        for chunk in audio_generator:
                            f.write(chunk)
                else:
                    raise

            # Convert to WAV for consistent processing
            subprocess.run([
                "ffmpeg", "-y", "-i", str(seg_path),
                "-ar", "22050", "-ac", "1",
                str(wav_path),
            ], check=True, capture_output=True)
            seg_path.unlink()  # Remove MP3

            # Adjust speed to fit original timing window
            _fit_to_duration(wav_path, seg.end - seg.start, config.max_speed_factor)

            progress.update(task, advance=1)

    console.print(f"[green]✓ Generated {len(segments)} dubbed segments[/]")
    return dubbed_dir


def _fit_to_duration(audio_path: Path, target_duration: float, max_factor: float):
    """Speed up/slow down audio to fit within the target duration."""
    audio = AudioSegment.from_wav(str(audio_path))
    current_duration = len(audio) / 1000.0

    if current_duration <= 0 or target_duration <= 0:
        return

    ratio = current_duration / target_duration

    if ratio > max_factor:
        # Too long even at max speed - truncate with fade
        ratio = max_factor

    if abs(ratio - 1.0) < 0.05:
        return  # Close enough, don't modify

    # Use ffmpeg atempo filter for speed adjustment
    temp_path = str(audio_path) + ".tmp.wav"

    # atempo only accepts 0.5 to 2.0, chain filters for larger changes
    filters = []
    r = ratio
    while r > 2.0:
        filters.append("atempo=2.0")
        r /= 2.0
    while r < 0.5:
        filters.append("atempo=0.5")
        r *= 2.0
    filters.append(f"atempo={r:.4f}")

    subprocess.run([
        "ffmpeg", "-y",
        "-i", str(audio_path),
        "-filter:a", ",".join(filters),
        temp_path,
    ], check=True, capture_output=True)

    os.replace(temp_path, str(audio_path))


# ─── Step 6: Mix Final Video ───────────────────────────────────────

def mix_final_video(
    video_path: Path,
    audio_path: Path,
    segments: list[Segment],
    config: PipelineConfig,
) -> Path:
    """Combine dubbed audio segments and mix with original video."""
    console.rule("[bold blue]Step 6: Mixing Final Video")

    output_path = config.output_dir / f"dubbed_{config.target_lang.lower()}.mp4"

    # Build a full-length audio track from segments
    console.print("Assembling full audio track...")

    # Get original audio duration
    probe = subprocess.run(
        ["ffmpeg", "-i", str(audio_path), "-f", "null", "-"],
        capture_output=True, text=True
    )
    # Read original audio to get duration
    original_audio = AudioSegment.from_wav(str(audio_path))
    total_duration_ms = len(original_audio)

    # Create silent base track
    full_track = AudioSegment.silent(duration=total_duration_ms, frame_rate=22050)

    # Overlay each dubbed segment at its timestamp
    for seg in segments:
        if not seg.audio_path or not Path(seg.audio_path).exists():
            continue
        dubbed_chunk = AudioSegment.from_wav(seg.audio_path)
        position_ms = int(seg.start * 1000)
        full_track = full_track.overlay(dubbed_chunk, position=position_ms)

    # Export assembled audio
    assembled_path = config.output_dir / "assembled_audio.wav"
    full_track.export(str(assembled_path), format="wav")

    # Mux with video
    console.print("Muxing audio with video...")
    subprocess.run([
        "ffmpeg", "-y",
        "-i", str(video_path),
        "-i", str(assembled_path),
        "-c:v", "copy",
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-shortest",
        str(output_path),
    ], check=True)

    file_size = output_path.stat().st_size / (1024 * 1024)
    console.print(f"[green bold]✓ Done! Output: {output_path} ({file_size:.1f} MB)[/]")
    return output_path


# ─── CLI ────────────────────────────────────────────────────────────

@click.command()
@click.argument("url")
@click.option("--target-lang", "-l", default="English", help="Target language (default: English)")
@click.option("--output-dir", "-o", default="./output", help="Output directory")
@click.option("--whisper-model", "-m", default="large-v3", help="Whisper model size")
@click.option("--skip-to", type=int, default=0, help="Skip to step N (1-6)")
@click.option("--num-speakers", "-s", type=int, default=None, help="Force exact number of speakers")
@click.option("--min-speakers", type=int, default=None, help="Minimum number of speakers")
@click.option("--max-speakers", type=int, default=None, help="Maximum number of speakers")
def main(url: str, target_lang: str, output_dir: str, whisper_model: str, skip_to: int,
         num_speakers: int, min_speakers: int, max_speakers: int):
    """
    XSlate: Translate a Korean interview video into another language
    with individually cloned voices for each speaker.

    Example: python xslate.py https://youtu.be/KA6OilIOjcI
    """
    config = PipelineConfig(
        url=url,
        target_lang=target_lang,
        output_dir=Path(output_dir),
        whisper_model=whisper_model,
        num_speakers=num_speakers,
        min_speakers=min_speakers,
        max_speakers=max_speakers,
    )

    config.output_dir.mkdir(parents=True, exist_ok=True)

    console.print(f"\n[bold magenta]╔══════════════════════════════════════╗[/]")
    console.print(f"[bold magenta]║      K-pop XSlate Voice Dubber       ║[/]")
    console.print(f"[bold magenta]╚══════════════════════════════════════╝[/]\n")
    console.print(f"  URL:      {config.url}")
    console.print(f"  Target:   {config.target_lang}")
    console.print(f"  Device:   {config.device}")
    console.print(f"  Output:   {config.output_dir}\n")

    # Step 1: Download
    video_path, audio_path = download_video(config)

    # Step 2: Transcribe + Diarize
    segments = transcribe_and_diarize(audio_path, config)

    # Step 3: Extract speaker voice samples
    speaker_samples = extract_speaker_samples(audio_path, segments, config)

    # Step 4: Translate
    segments = translate_segments(segments, config)

    # Step 5: Generate dubbed audio with cloned voices
    generate_dubbed_audio(segments, speaker_samples, config)

    # Step 6: Mix final video
    final_path = mix_final_video(video_path, audio_path, segments, config)

    console.print(f"\n[bold green]🎬 Your dubbed video is ready: {final_path}[/]")
    console.print(f"[dim]Tip: Compare with original to check quality[/]\n")


if __name__ == "__main__":
    main()
