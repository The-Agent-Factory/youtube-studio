"""
Setup script for K-pop XSlate.
Handles dependency installation in the correct order.

Usage: python setup.py
"""

import subprocess
import sys


def run(cmd, desc):
    print(f"\n{'='*60}")
    print(f"  {desc}")
    print(f"{'='*60}")
    result = subprocess.run(cmd, shell=True)
    if result.returncode != 0:
        print(f"\n[ERROR] Failed: {desc}")
        print(f"Command: {cmd}")
        return False
    return True


def main():
    print("""
    ╔══════════════════════════════════════╗
    ║     K-pop XSlate - Setup Script      ║
    ╚══════════════════════════════════════╝
    """)

    steps = [
        # PyTorch with CUDA 12.8 (RTX 5090)
        (
            f"{sys.executable} -m pip install torch torchaudio torchvision --index-url https://download.pytorch.org/whl/cu128",
            "Installing PyTorch with CUDA 12.8 support",
        ),
        # Core audio/video tools
        (
            f"{sys.executable} -m pip install pydub soundfile librosa numpy",
            "Installing audio processing libraries",
        ),
        # WhisperX (includes openai-whisper)
        (
            f"{sys.executable} -m pip install git+https://github.com/m-bain/whisperX.git",
            "Installing WhisperX (transcription + alignment)",
        ),
        # Pyannote for speaker diarization
        (
            f"{sys.executable} -m pip install pyannote.audio",
            "Installing pyannote (speaker diarization)",
        ),
        # ElevenLabs for voice cloning + TTS
        (
            f"{sys.executable} -m pip install elevenlabs",
            "Installing ElevenLabs (voice cloning)",
        ),
        # Other utilities
        (
            f"{sys.executable} -m pip install anthropic python-dotenv rich click yt-dlp",
            "Installing utilities",
        ),
    ]

    for cmd, desc in steps:
        if not run(cmd, desc):
            print(f"\n  Setup failed at: {desc}")
            print("Try running the command manually to see detailed errors.")
            sys.exit(1)

    # Verify GPU access
    print(f"\n{'='*60}")
    print("  Verifying GPU access...")
    print(f"{'='*60}")
    subprocess.run(
        [sys.executable, "-c",
         "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); "
         "print(f'GPU: {torch.cuda.get_device_name(0)}') if torch.cuda.is_available() else None"],
    )

    print(f"""
    ╔══════════════════════════════════════╗
    ║          Setup Complete!             ║
    ╚══════════════════════════════════════╝

    Next steps:
    1. Copy .env.example to .env and add your API keys:
       - ANTHROPIC_API_KEY (for translation)
       - HF_TOKEN (for speaker diarization)
       - ELEVENLABS_API_KEY (for voice cloning)

    2. Accept pyannote terms at:
       https://huggingface.co/pyannote/speaker-diarization-3.1
       https://huggingface.co/pyannote/segmentation-3.0

    3. Run the pipeline:
       python xslate.py https://youtu.be/KA6OilIOjcI
    """)


if __name__ == "__main__":
    main()
