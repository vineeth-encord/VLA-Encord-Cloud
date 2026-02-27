"""
VLA Editor Agents for DoorDash × Encord Demo.

Two agents powered by Gemini 2.0 Flash:
  - vla_frame_agent:  Annotates the current frame (~2s)
  - vla_video_agent:  Annotates every Nth frame in the video (~1-3 min)

Deploy as GCP Cloud Functions:
  gcloud functions deploy vla_frame_agent --entry-point vla_frame_agent ...
  gcloud functions deploy vla_video_agent --entry-point vla_video_agent ...
"""

from pathlib import Path
from typing import Annotated

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from encord.objects.ontology_labels_impl import LabelRowV2
from encord_agents.core.data_model import FrameData
from encord_agents.core.dependencies import Depends
from encord_agents.core.utils import get_user_client
from encord_agents.gcp import editor_agent
from encord_agents.gcp.dependencies import dep_asset, dep_single_frame

from config import FRAME_SAMPLE_INTERVAL, PROJECT_HASH
from inference import run_gemini_inference
from ontology_mapper import add_classification_predictions, add_object_predictions

# ---------------------------------------------------------------------------
# Shared setup — runs once at cold start
# ---------------------------------------------------------------------------

client = get_user_client()
project = client.get_project(PROJECT_HASH)
ontology_structure = project.ontology_structure


# ---------------------------------------------------------------------------
# Agent 1: Single Frame (~2s)
# ---------------------------------------------------------------------------


@editor_agent()
def vla_frame_agent(
    frame_data: FrameData,
    lr: LabelRowV2,
    content: Annotated[NDArray[np.uint8], Depends(dep_single_frame)],
) -> None:
    """Annotate the current frame with VLA objects and classifications."""
    print(f"[vla_frame_agent] Processing frame {frame_data.frame}")

    image = Image.fromarray(content)
    predictions = run_gemini_inference(image)

    n_objects = add_object_predictions(
        predictions, lr, ontology_structure, frame_data.frame
    )
    n_classifications = add_classification_predictions(
        predictions, lr, ontology_structure, frame_data.frame
    )

    print(
        f"[vla_frame_agent] Frame {frame_data.frame}: "
        f"{n_objects} objects, {n_classifications} classifications"
    )
    lr.save()


# ---------------------------------------------------------------------------
# Agent 2: Full Video (~1-3 min)
# ---------------------------------------------------------------------------


@editor_agent()
def vla_video_agent(
    frame_data: FrameData,
    lr: LabelRowV2,
    asset: Annotated[Path, Depends(dep_asset)],
) -> None:
    """Annotate every Nth frame in the video with VLA objects and classifications."""
    print(f"[vla_video_agent] Processing video: {asset}")

    cap = cv2.VideoCapture(str(asset))
    if not cap.isOpened():
        print(f"[vla_video_agent] ERROR: Could not open video {asset}")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    interval = FRAME_SAMPLE_INTERVAL
    frames_to_process = list(range(0, total_frames, interval))

    print(
        f"[vla_video_agent] {total_frames} total frames, "
        f"processing {len(frames_to_process)} frames (every {interval}th)"
    )

    total_objects = 0
    total_classifications = 0

    for frame_idx in frames_to_process:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame_bgr = cap.read()
        if not ret:
            print(f"  Frame {frame_idx}: could not read, skipping")
            continue

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(frame_rgb)

        try:
            predictions = run_gemini_inference(image)

            n_obj = add_object_predictions(
                predictions, lr, ontology_structure, frame_idx
            )
            n_cls = add_classification_predictions(
                predictions, lr, ontology_structure, frame_idx
            )

            total_objects += n_obj
            total_classifications += n_cls

            if frame_idx % (interval * 5) == 0:
                print(
                    f"  Frame {frame_idx}/{total_frames}: "
                    f"{n_obj} objects, {n_cls} classifications"
                )
        except Exception as e:
            print(f"  Frame {frame_idx}: inference failed — {e}")
            continue

    cap.release()

    print(
        f"[vla_video_agent] Done: {total_objects} objects, "
        f"{total_classifications} classifications across {len(frames_to_process)} frames"
    )
    lr.save()
