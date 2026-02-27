"""
Configuration for VLA Editor Agents.

Environment variables:
    VLA_PROJECT_HASH   — Encord project hash for the VLA Egocentric project
    GOOGLE_API_KEY     — Gemini API key
    FRAME_INTERVAL     — (video agent) annotate every Nth frame (default: 5)
"""

import os

PROJECT_HASH = os.environ.get("VLA_PROJECT_HASH", "")
GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY", "")
GEMINI_MODEL = "gemini-2.0-flash"
FRAME_SAMPLE_INTERVAL = int(os.environ.get("FRAME_INTERVAL", "5"))
