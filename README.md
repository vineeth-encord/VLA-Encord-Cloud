# VLA Editor Agent — DoorDash x Encord Demo

Encord Editor Agents powered by Gemini 2.0 Flash for real-time VLA annotation of egocentric video.

Two modes:
- **Frame agent** — annotates the current frame in ~2 seconds
- **Video agent** — annotates every Nth frame in the video in ~1-3 minutes

## Setup

```bash
pip install -r requirements.txt
```

### Environment Variables

```bash
export ENCORD_SSH_KEY_PATH=~/.ssh/id_ed25519      # Encord SSH key
export GOOGLE_API_KEY=<your-gemini-api-key>         # Gemini API key
export VLA_PROJECT_HASH=<project-hash>              # From VLA-light-pass/project_hashes.json → vla.project_hash
```

## Local Testing

1. Open the Encord Label Editor on a VLA project video frame
2. Copy the page URL
3. Run:

```bash
# Test single-frame agent
encord-agents test local vla_frame_agent '<editor-url>'

# Test full-video agent
encord-agents test local vla_video_agent '<editor-url>'
```

4. Refresh the editor to see annotations

## GCP Deployment

### Prerequisites

1. Authenticate: `gcloud auth login`
2. Set project: `gcloud config set project <PROJECT_ID>`
3. Create secret: `echo -n "$(cat ~/.ssh/id_ed25519)" | gcloud secrets create ENCORD_SSH_KEY --data-file=-`

### Deploy

```bash
export GOOGLE_API_KEY=<key>
export VLA_PROJECT_HASH=<hash>
bash deploy.sh
```

### Register in Encord

1. Copy both Cloud Function URLs from the deploy output
2. Go to Encord > Project Settings > Editor Agents > Add Agent
3. Add both URLs

## What It Annotates

### Objects (bounding boxes)
- **Active Hand** — hand side, state, grasp type
- **Manipulated Object** — category, affordances, interaction phase
- **Target Location** — location type, accessibility
- **Person / Recipient** — role, attention state
- **Obstacle / Hazard** — type, severity

### Frame Classifications
- **Action Phase** — navigating, carrying, placing, etc.
- **Scene Environment** — outdoor, indoor, lobby, corridor, etc.
- **Video Quality** — shake, blur, occlusion, lighting flags
- **Task Completion** — delivery outcome (final frame only)

## Configuration

| Env Var | Description | Default |
|---------|-------------|---------|
| `VLA_PROJECT_HASH` | Encord project hash | required |
| `GOOGLE_API_KEY` | Gemini API key | required |
| `FRAME_INTERVAL` | Video agent: annotate every Nth frame | 5 |
