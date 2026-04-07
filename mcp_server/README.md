# XSlate MCP Server

MCP (Model Context Protocol) server that wraps the K-pop voice dubbing pipeline.

## Prerequisites

The parent `xslate.py` pipeline and all its dependencies must be installed:
- yt-dlp, ffmpeg, WhisperX, pyannote, ElevenLabs, Anthropic SDK
- See the root `requirements.txt` for the full list

A `.env` file at the project root with:
```
ANTHROPIC_API_KEY=sk-...
HF_TOKEN=hf_...
ELEVENLABS_API_KEY=...
```

## Install

```bash
cd C:\Users\lafla\claude_projects\k-pop-xslate\mcp_server
pip install -e .
```

## Run Standalone (for testing)

```bash
# Via module
python -m mcp_server

# Via entry point (after pip install)
xslate-mcp
```

## Tools

| Tool | Description |
|------|-------------|
| `xslate_dub` | Start dubbing a YouTube video. Returns a job ID immediately. |
| `xslate_status` | Check progress of a running job (shows which pipeline steps are done). |
| `xslate_list_projects` | List all completed dubbing projects in the output directory. |

## Claude Desktop Configuration

Add this to your `claude_desktop_config.json`:

**Windows** (`%APPDATA%\Claude\claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "xslate": {
      "command": "python",
      "args": ["-m", "mcp_server"],
      "cwd": "C:\\Users\\lafla\\claude_projects\\k-pop-xslate"
    }
  }
}
```

**Alternative** (using the installed entry point):

```json
{
  "mcpServers": {
    "xslate": {
      "command": "xslate-mcp"
    }
  }
}
```

## Claude Code Configuration

Add to your `.mcp.json` or run:

```bash
claude mcp add xslate -- python -m mcp_server --cwd C:\Users\lafla\claude_projects\k-pop-xslate
```

## How It Works

- `xslate_dub` launches `xslate.py` as a detached subprocess and returns a job ID
- The pipeline runs in the background (typically 5-15 minutes depending on video length)
- `xslate_status` checks which pipeline artifacts exist on disk to report progress
- Jobs are tracked in-memory; restarting the server clears the job list
