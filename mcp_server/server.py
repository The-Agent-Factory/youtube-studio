"""
XSlate MCP Server
==================
FastMCP server wrapping the K-pop voice dubbing pipeline.

Tools:
  - xslate_dub: Launch a dubbing job (async, returns job ID)
  - xslate_status: Check job progress
  - xslate_list_projects: List completed dubs
"""

import json
import os
import subprocess
import sys
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastmcp import FastMCP

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / ".env"
OUTPUT_ROOT = PROJECT_ROOT / "output"

# Load environment variables from the project .env
load_dotenv(ENV_PATH)

# ---------------------------------------------------------------------------
# Job tracking (in-memory, reset on server restart)
# ---------------------------------------------------------------------------


class JobState(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class Job:
    job_id: str
    url: str
    target_lang: str
    num_speakers: Optional[int]
    state: JobState = JobState.QUEUED
    output_dir: str = ""
    output_file: str = ""
    error: str = ""
    started_at: str = ""
    finished_at: str = ""
    pid: Optional[int] = None


_jobs: dict[str, Job] = {}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_RUNNER_SCRIPT = PROJECT_ROOT / "xslate.py"


def _build_dub_command(job: Job) -> list[str]:
    """Build the command line to invoke xslate.py as a subprocess."""
    cmd = [
        sys.executable,
        str(_RUNNER_SCRIPT),
        job.url,
        "--target-lang", job.target_lang,
        "--output-dir", job.output_dir,
    ]
    if job.num_speakers is not None:
        cmd.extend(["--num-speakers", str(job.num_speakers)])
    return cmd


def _check_process_alive(pid: int) -> bool:
    """Check if a process with the given PID is still running."""
    try:
        os.kill(pid, 0)
        return True
    except (OSError, ProcessLookupError):
        return False


def _refresh_job_state(job: Job) -> None:
    """Update job state by checking process and output files."""
    if job.state not in (JobState.QUEUED, JobState.RUNNING):
        return

    if job.pid is not None and not _check_process_alive(job.pid):
        # Process finished - check if output exists
        output_dir = Path(job.output_dir)
        expected_output = output_dir / f"dubbed_{job.target_lang.lower()}.mp4"

        if expected_output.exists():
            job.state = JobState.COMPLETED
            job.output_file = str(expected_output)
            job.finished_at = datetime.now(timezone.utc).isoformat()
        else:
            log_path = output_dir / "xslate_job.log"
            error_msg = "Process exited without producing output."
            if log_path.exists():
                try:
                    tail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
                    error_msg += f"\n\nLast log output:\n{tail}"
                except Exception:
                    pass
            job.state = JobState.FAILED
            job.error = error_msg
            job.finished_at = datetime.now(timezone.utc).isoformat()


def _scan_project_dir(directory: Path, name: str) -> Optional[dict]:
    """Check if a directory looks like an xslate project and extract metadata.

    Returns a project dict if the directory contains pipeline artifacts,
    or None if it does not look like a project.
    """
    has_segments = (directory / "segments.json").exists()
    has_dubbed = bool(list(directory.glob("dubbed_*.mp4")))

    if not has_segments and not has_dubbed:
        return None

    project: dict = {
        "name": name,
        "path": str(directory),
    }

    dubbed_files = list(directory.glob("dubbed_*.mp4"))
    if dubbed_files:
        video = dubbed_files[0]
        project["output_video"] = str(video)
        project["file_size_mb"] = round(video.stat().st_size / (1024 * 1024), 1)
        lang = video.stem.replace("dubbed_", "")
        project["target_lang"] = lang
        project["status"] = "completed"
    else:
        project["status"] = "incomplete"

    segments_path = directory / "segments.json"
    if segments_path.exists():
        try:
            with open(segments_path, encoding="utf-8") as f:
                segments_data = json.load(f)
            speakers = set(s.get("speaker", "?") for s in segments_data)
            project["num_segments"] = len(segments_data)
            project["speakers"] = sorted(speakers)
            total_duration = max(
                (s.get("end", 0) for s in segments_data), default=0
            )
            project["duration_sec"] = round(total_duration, 1)
        except (json.JSONDecodeError, KeyError):
            pass

    return project


# ---------------------------------------------------------------------------
# FastMCP Server
# ---------------------------------------------------------------------------

mcp = FastMCP(
    name="xslate",
    instructions=(
        "XSlate is a Korean video dubbing pipeline. "
        "Use xslate_dub to start dubbing a YouTube video, "
        "xslate_status to check progress, and "
        "xslate_list_projects to see completed dubs."
    ),
)


@mcp.tool()
def xslate_dub(
    url: str,
    target_lang: str = "English",
    num_speakers: Optional[int] = None,
) -> str:
    """Start dubbing a Korean YouTube video into another language.

    This launches the full pipeline as a background process and returns
    immediately with a job ID. Use xslate_status to check progress.

    The pipeline: download -> transcribe/diarize -> translate -> voice clone + TTS -> mix video.

    Args:
        url: YouTube URL to dub (e.g. https://youtu.be/KA6OilIOjcI)
        target_lang: Target language for dubbing (default: English)
        num_speakers: Force a specific number of speakers for diarization (optional)

    Returns:
        JSON with job_id, status, and output_dir
    """
    job_id = uuid.uuid4().hex[:12]

    # Each job gets its own output directory based on video ID + timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    video_id = url.rstrip("/").split("/")[-1].split("?")[0].split("=")[-1]
    safe_id = "".join(c if c.isalnum() else "_" for c in video_id)[:20]
    output_dir = OUTPUT_ROOT / f"{safe_id}_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    job = Job(
        job_id=job_id,
        url=url,
        target_lang=target_lang,
        num_speakers=num_speakers,
        state=JobState.RUNNING,
        output_dir=str(output_dir),
        started_at=datetime.now(timezone.utc).isoformat(),
    )

    cmd = _build_dub_command(job)

    # Launch as a detached subprocess, capturing output to a log file
    log_path = output_dir / "xslate_job.log"
    log_file = open(log_path, "w", encoding="utf-8")

    proc = subprocess.Popen(
        cmd,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        cwd=str(PROJECT_ROOT),
        # On Windows, CREATE_NEW_PROCESS_GROUP prevents the child from
        # being killed when the MCP server stops.
        creationflags=(
            subprocess.CREATE_NEW_PROCESS_GROUP
            if sys.platform == "win32"
            else 0
        ),
    )

    job.pid = proc.pid
    _jobs[job_id] = job

    return json.dumps({
        "job_id": job_id,
        "status": job.state.value,
        "url": url,
        "target_lang": target_lang,
        "num_speakers": num_speakers,
        "output_dir": str(output_dir),
        "log_file": str(log_path),
        "message": (
            f"Dubbing job started (PID {proc.pid}). "
            f"This will take several minutes. "
            f"Use xslate_status(job_id='{job_id}') to check progress."
        ),
    }, indent=2)


@mcp.tool()
def xslate_status(job_id: str) -> str:
    """Check the status of a running dubbing job.

    Args:
        job_id: The job ID returned by xslate_dub

    Returns:
        JSON with current status, progress indicators, and output path if complete
    """
    job = _jobs.get(job_id)
    if job is None:
        return json.dumps({
            "error": f"No job found with ID '{job_id}'",
            "known_jobs": list(_jobs.keys()),
        }, indent=2)

    _refresh_job_state(job)

    result: dict = {
        "job_id": job.job_id,
        "status": job.state.value,
        "url": job.url,
        "target_lang": job.target_lang,
        "started_at": job.started_at,
    }

    # Add progress indicators by checking which pipeline artifacts exist
    output_dir = Path(job.output_dir)
    dubbed_segments_dir = output_dir / "dubbed_segments"
    progress_steps = {
        "1_downloaded": (output_dir / "source" / "video.mp4").exists(),
        "2_transcribed": (output_dir / "segments.json").exists(),
        "3_translated": (output_dir / "translated.json").exists(),
        "4_voices_cloned": (output_dir / "voice_ids.json").exists(),
        "5_dubbed_segments": (
            dubbed_segments_dir.is_dir()
            and any(dubbed_segments_dir.iterdir())
        ),
        "6_final_video": (
            output_dir / f"dubbed_{job.target_lang.lower()}.mp4"
        ).exists(),
    }
    result["progress"] = progress_steps

    completed = sum(1 for v in progress_steps.values() if v)
    result["progress_summary"] = f"{completed}/6 steps complete"

    if job.state == JobState.COMPLETED:
        result["output_file"] = job.output_file
        result["finished_at"] = job.finished_at
    elif job.state == JobState.FAILED:
        result["error"] = job.error
        result["finished_at"] = job.finished_at

    # Include last few lines of log for context
    log_path = output_dir / "xslate_job.log"
    if log_path.exists():
        try:
            log_text = log_path.read_text(encoding="utf-8", errors="replace")
            lines = log_text.strip().split("\n")
            result["recent_log"] = "\n".join(lines[-10:])
        except Exception:
            pass

    return json.dumps(result, indent=2)


@mcp.tool()
def xslate_list_projects() -> str:
    """List all completed dubbing projects in the output directory.

    Scans the output directory for projects that contain pipeline artifacts
    (segments.json, dubbed videos). Handles both flat output layout (from CLI)
    and per-job subdirectory layout (from MCP).

    Returns:
        JSON list of projects with metadata (path, language, file size, segments count)
    """
    projects: list[dict] = []

    if not OUTPUT_ROOT.exists():
        return json.dumps(
            {"projects": [], "output_dir": str(OUTPUT_ROOT)}, indent=2
        )

    # Check if the output root itself is a project (flat structure from CLI)
    root_project = _scan_project_dir(OUTPUT_ROOT, "output")
    if root_project is not None:
        projects.append(root_project)

    # Scan subdirectories for additional projects (MCP job structure)
    for item in sorted(OUTPUT_ROOT.iterdir()):
        if not item.is_dir():
            continue
        sub_project = _scan_project_dir(item, item.name)
        if sub_project is not None:
            projects.append(sub_project)

    return json.dumps({
        "projects": projects,
        "total": len(projects),
        "output_dir": str(OUTPUT_ROOT),
    }, indent=2)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Run the XSlate MCP server."""
    mcp.run()


if __name__ == "__main__":
    main()
