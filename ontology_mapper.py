"""
Maps Gemini VLA predictions to Encord label objects.

Converts the structured JSON from Gemini into ObjectInstance and
ClassificationInstance objects, then adds them to the LabelRowV2.
"""

import traceback

from encord.objects import Object, Classification
from encord.objects.coordinates import (
    BoundingBoxCoordinates,
    PointCoordinate,
    PolygonCoordinates,
)
from encord.objects.ontology_labels_impl import LabelRowV2
from encord.objects.ontology_structure import OntologyStructure
from encord.objects.attributes import (
    ChecklistAttribute,
    Option,
    RadioAttribute,
)


# Object types that use POLYGON shape in the VLA ontology
POLYGON_OBJECTS = {"Active Hand"}


def _bbox_to_polygon(bbox: dict) -> PolygonCoordinates:
    """Convert a bbox dict {x, y, w, h} to a 4-corner PolygonCoordinates."""
    x, y, w, h = bbox["x"], bbox["y"], bbox["w"], bbox["h"]
    return PolygonCoordinates(
        values=[
            PointCoordinate(x=x, y=y),
            PointCoordinate(x=x + w, y=y),
            PointCoordinate(x=x + w, y=y + h),
            PointCoordinate(x=x, y=y + h),
        ]
    )


def _bbox_to_coordinates(bbox: dict) -> BoundingBoxCoordinates:
    """Convert a bbox dict {x, y, w, h} to BoundingBoxCoordinates."""
    return BoundingBoxCoordinates(
        top_left_x=bbox["x"],
        top_left_y=bbox["y"],
        width=bbox["w"],
        height=bbox["h"],
    )


def _set_attribute(instance, ontology_obj, attr_name: str, value, attr_type):
    """Set a radio or checklist attribute on an object/classification instance.

    Args:
        instance: The ObjectInstance or ClassificationInstance.
        ontology_obj: The ontology Object or Classification definition.
        attr_name: Attribute title to look up.
        value: String (radio) or list of strings (checklist).
        attr_type: RadioAttribute or ChecklistAttribute class.
    """
    try:
        attr = ontology_obj.get_child_by_title(title=attr_name, type_=attr_type)
    except Exception:
        return  # Attribute not found in ontology — skip

    if attr_type is RadioAttribute:
        try:
            option = attr.get_child_by_title(title=str(value), type_=Option)
            instance.set_answer(attribute=attr, answer=option)
        except Exception:
            pass  # Option value not found — skip
    elif attr_type is ChecklistAttribute:
        if not isinstance(value, list):
            value = [value]
        options = []
        for v in value:
            try:
                opt = attr.get_child_by_title(title=str(v), type_=Option)
                options.append(opt)
            except Exception:
                pass
        if options:
            instance.set_answer(attribute=attr, answer=options, overwrite=True)


# Attribute type mapping for each object type in the VLA ontology
OBJECT_ATTRIBUTE_TYPES = {
    "Active Hand": {
        "hand_side": RadioAttribute,
        "hand_state": RadioAttribute,
        "grasp_type": RadioAttribute,
    },
    "Manipulated Object": {
        "object_category": RadioAttribute,
        "affordances": ChecklistAttribute,
        "interaction_phase": RadioAttribute,
    },
    "Target Location": {
        "location_type": RadioAttribute,
        "accessibility": RadioAttribute,
    },
    "Person / Recipient": {
        "person_role": RadioAttribute,
        "attention_state": RadioAttribute,
    },
    "Obstacle / Hazard": {
        "hazard_type": RadioAttribute,
        "severity": RadioAttribute,
    },
}

CLASSIFICATION_ATTRIBUTE_TYPES = {
    "Action Phase": RadioAttribute,
    "Scene Environment": RadioAttribute,
    "Video Quality": ChecklistAttribute,
    "Task Completion": RadioAttribute,
}


def add_object_predictions(
    predictions: dict,
    label_row: LabelRowV2,
    ontology_structure: OntologyStructure,
    frame_num: int,
) -> int:
    """Create ObjectInstance entries from Gemini predictions and add to label_row.

    Returns the number of objects successfully added.
    """
    added = 0
    for obj_pred in predictions.get("objects", []):
        obj_name = obj_pred.get("name", "")
        bbox = obj_pred.get("bbox")
        attributes = obj_pred.get("attributes", {})

        if not obj_name or not bbox:
            continue

        try:
            obj_def = ontology_structure.get_child_by_title(
                title=obj_name, type_=Object
            )
        except Exception:
            print(f"  Skipping unknown object type: {obj_name}")
            continue

        try:
            instance = obj_def.create_instance()

            # Set coordinates based on shape type
            if obj_name in POLYGON_OBJECTS:
                coords = _bbox_to_polygon(bbox)
            else:
                coords = _bbox_to_coordinates(bbox)

            instance.set_for_frames(
                coordinates=coords,
                frames=frame_num,
                confidence=0.7,
                manual_annotation=False,
            )

            # Set attributes
            attr_types = OBJECT_ATTRIBUTE_TYPES.get(obj_name, {})
            for attr_name, attr_value in attributes.items():
                attr_type = attr_types.get(attr_name)
                if attr_type and attr_value is not None:
                    _set_attribute(instance, obj_def, attr_name, attr_value, attr_type)

            label_row.add_object_instance(instance)
            added += 1

        except Exception:
            traceback.print_exc()
            print(f"  Failed to add object: {obj_name}")

    return added


def add_classification_predictions(
    predictions: dict,
    label_row: LabelRowV2,
    ontology_structure: OntologyStructure,
    frame_num: int,
) -> int:
    """Create ClassificationInstance entries from Gemini predictions and add to label_row.

    Returns the number of classifications successfully added.
    """
    added = 0
    classifications = predictions.get("classifications", {})

    for cls_name, cls_value in classifications.items():
        if cls_value is None:
            continue

        attr_type = CLASSIFICATION_ATTRIBUTE_TYPES.get(cls_name)
        if attr_type is None:
            print(f"  Skipping unknown classification: {cls_name}")
            continue

        try:
            cls_def = ontology_structure.get_child_by_title(
                title=cls_name, type_=Classification
            )
        except Exception:
            print(f"  Skipping classification not in ontology: {cls_name}")
            continue

        try:
            instance = cls_def.create_instance()

            # The classification has an attribute with the same name as the classification
            _set_attribute(instance, cls_def, cls_name, cls_value, attr_type)

            instance.set_for_frames(
                frames=frame_num,
                confidence=0.7,
                manual_annotation=False,
            )

            label_row.add_classification_instance(instance)
            added += 1

        except Exception:
            traceback.print_exc()
            print(f"  Failed to add classification: {cls_name}")

    return added
