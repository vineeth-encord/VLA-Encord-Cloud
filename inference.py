"""
Gemini 2.0 Flash inference for VLA egocentric video annotation.

Sends a single frame image to Gemini with a structured VLA ontology prompt,
receives structured JSON with detected objects (bounding boxes + attributes)
and frame-level classifications.
"""

import base64
import io
import json

import requests
from PIL import Image

from config import GEMINI_MODEL, GOOGLE_API_KEY

GEMINI_API_URL = (
    f"https://generativelanguage.googleapis.com/v1beta/models/"
    f"{GEMINI_MODEL}:generateContent"
)

SYSTEM_PROMPT = """\
You are a VLA (Vision-Language-Action) annotation model for egocentric video.
You analyze first-person video frames showing hand manipulation tasks
(e.g., picking up objects, carrying items, interacting with doors/surfaces).

Your job: detect all visible objects and classify the frame according to the
VLA ontology below. Return ONLY valid JSON matching the schema.

=== VLA ONTOLOGY ===

OBJECTS (detect with bounding boxes, normalized 0-1 coordinates):

1. "Active Hand" — The dominant/active hand performing an action.
   Attributes:
   - hand_side: "left" | "right" | "both"
   - hand_state: "empty" | "holding_rigid" | "holding_flexible" | "in_contact" | "reaching"
   - grasp_type: "power_grasp" | "pinch_grasp" | "hook_grasp" | "none"

2. "Manipulated Object" — Object the agent is interacting with or about to interact with.
   Attributes:
   - object_category: "package_bag" | "package_box" | "package_envelope" | "food_container" | "food_bag" | "beverage" | "door_handle" | "doorbell" | "keypad" | "mailbox" | "phone_device" | "other"
   - affordances (list): "graspable" | "pushable" | "openable" | "pressable" | "liftable" | "fragile" | "heavy"
   - interaction_phase: "approaching" | "grasping" | "carrying" | "placing" | "releasing" | "none"

3. "Target Location" — Where the object is being delivered to or retrieved from.
   Attributes:
   - location_type: "front_door" | "doorstep" | "mailbox" | "lobby_desk" | "locker" | "hand_to_person" | "doorman" | "other"
   - accessibility: "direct_access" | "requires_keypad" | "requires_doorbell" | "requires_buzzer" | "gated"

4. "Person / Recipient" — Any person visible in the scene.
   Attributes:
   - person_role: "recipient" | "bystander" | "doorman" | "unknown"
   - attention_state: "looking_at_agent" | "aware_of_agent" | "unaware" | "approaching"

5. "Obstacle / Hazard" — Objects or elements that affect navigation or safe delivery.
   Attributes:
   - hazard_type: "vehicle" | "cyclist" | "pedestrian" | "step_curb" | "wet_surface" | "narrow_passage" | "dog_animal" | "other"
   - severity: "minor" | "moderate" | "blocking"

FRAME CLASSIFICATIONS (one per frame):

1. "Action Phase" (required, radio):
   "navigating_to_location" | "approaching_entrance" | "interacting_with_access_control" | "carrying_item" | "placing_item" | "handing_item_to_person" | "scanning_confirming" | "returning_to_vehicle" | "waiting" | "other"

2. "Scene Environment" (required, radio):
   "outdoor_street" | "outdoor_parking" | "outdoor_path" | "building_lobby" | "building_hallway" | "building_elevator" | "apartment_corridor" | "residential_front" | "commercial_entrance" | "other"

3. "Video Quality" (optional, checklist — list zero or more):
   "camera_shake" | "motion_blur" | "occlusion_heavy" | "low_light" | "overexposed" | "partial_frame" | "clean"

4. "Task Completion" (optional, radio — null if mid-task):
   "successful_delivery" | "left_at_door" | "handed_to_person" | "failed_no_access" | "failed_no_recipient" | "returned_to_vehicle"

=== RULES ===
- Only include objects that are clearly visible in the frame. Do NOT hallucinate objects.
- Bounding boxes use normalized coordinates: x and y are top-left corner, w and h are width/height, all in range [0, 1].
- If multiple hands are visible, create separate Active Hand entries for each.
- affordances is a list (checklist), all other object attributes are single values (radio).
- Video Quality is a list (checklist), all other classifications are single values (radio).
- Set Task Completion to null unless this appears to be the final frame of a delivery sequence.
"""

USER_PROMPT = """\
Analyze this egocentric video frame. Detect all visible objects with bounding boxes \
and classify the frame. Return JSON with this exact structure:

{
  "objects": [
    {
      "name": "<object type name>",
      "bbox": {"x": <float 0-1>, "y": <float 0-1>, "w": <float 0-1>, "h": <float 0-1>},
      "attributes": { "<attr_name>": "<value>" or ["value1", "value2"] }
    }
  ],
  "classifications": {
    "Action Phase": "<value>",
    "Scene Environment": "<value>",
    "Video Quality": ["<flag1>", ...],
    "Task Completion": "<value>" or null
  }
}
"""

def _image_to_b64(image: Image.Image) -> str:
    """Convert a PIL Image to base64-encoded JPEG string."""
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def run_gemini_inference(image: Image.Image) -> dict:
    """Send a single frame to Gemini 2.0 Flash, get structured VLA annotations.

    Uses the Gemini REST API directly (no google-auth dependency needed —
    just an API key in the query string).

    Args:
        image: PIL Image of the video frame.

    Returns:
        Dict with "objects" (list of detected objects with bboxes + attributes)
        and "classifications" (frame-level classifications).
    """
    image_b64 = _image_to_b64(image)

    payload = {
        "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [
            {
                "parts": [
                    {"text": USER_PROMPT},
                    {
                        "inline_data": {
                            "mime_type": "image/jpeg",
                            "data": image_b64,
                        }
                    },
                ]
            }
        ],
        "generationConfig": {
            "response_mime_type": "application/json",
            "temperature": 0.1,
            "maxOutputTokens": 4096,
        },
    }

    response = requests.post(
        GEMINI_API_URL,
        params={"key": GOOGLE_API_KEY},
        json=payload,
        timeout=30,
    )
    response.raise_for_status()

    data = response.json()
    raw_text = data["candidates"][0]["content"]["parts"][0]["text"]

    try:
        result = json.loads(raw_text)
    except (json.JSONDecodeError, ValueError) as e:
        print(f"Failed to parse Gemini response: {e}")
        print(f"Raw response: {raw_text[:500]}")
        result = {"objects": [], "classifications": {}}

    result.setdefault("objects", [])
    result.setdefault("classifications", {})

    return result
