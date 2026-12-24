"""Local language planning and speech synthesis for recorded scenes."""

from collections import defaultdict
from dataclasses import asdict, dataclass
from functools import lru_cache
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import subprocess
from time import monotonic, sleep
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener
import wave

from prototype.narration import PRIORITY_LABELS
from prototype.scene_context import build_scene
from prototype.view_motion import describe_view_motion
from .session import object_phrase


ROOT = Path(__file__).resolve().parents[1]
MODEL = "qwen2.5:0.5b"
VOICE = ROOT / "models" / "voices" / "en_US-lessac-medium.onnx"
SERVER = "http://127.0.0.1:11434"
OPENER = build_opener(ProxyHandler({}))
PROMPT = (
    "You are selecting facts for an accessible description of one frame of a recorded video. "
    "Choose the requested number of distinct object IDs in order of usefulness. Prefer nearby furniture, "
    "obstructions and landmarks. Include different parts of the view if useful. "
    "Choose one relation ID only if it connects two selected objects and adds useful information. "
    "Use relation 0 for no relation. Use only the supplied IDs. Return only the JSON object. "
    "An image location gives no evidence of walkability."
)


@dataclass(frozen=True)
class SceneNarration:
    seconds: float
    text: str
    audio: bytes | None
    facts: dict
    plan: dict
    provider: str
    status: str | None
    full: bool = False


def _request(path, payload=None, *, timeout=2):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = Request(SERVER + path, data, {"Content-Type": "application/json"})
    with OPENER.open(request, timeout=timeout) as response:
        return json.load(response)


def _ensure_server():
    try:
        _request("/api/version")
        return
    except (URLError, TimeoutError):
        executable = shutil.which("ollama")
        if not executable:
            raise RuntimeError("Install Ollama to use AI scene selection.") from None
    environment = dict(os.environ, OLLAMA_HOST="127.0.0.1:11434", OLLAMA_NO_CLOUD="1")
    workspace_models = ROOT / ".cache" / "drishti-ollama"
    if workspace_models.is_dir():
        environment["OLLAMA_MODELS"] = str(workspace_models)
    subprocess.Popen([executable, "serve"], env=environment, stdin=subprocess.DEVNULL,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    deadline = monotonic() + 5
    while monotonic() < deadline:
        try:
            _request("/api/version", timeout=0.6)
            return
        except (URLError, TimeoutError):
            sleep(0.2)
    raise RuntimeError("The local Ollama service could not be reached.")


def _candidates(scene):
    ordered = sorted(scene.objects, key=lambda obj: (
        not (obj.depth_m is not None and obj.depth_m <= 3 and obj.sector == "center" and obj.vertical != "upper"),
        obj.label not in PRIORITY_LABELS | {"stairs", "staircase", "doorway", "door", "person", "suitcase", "box"},
        obj.depth_m if obj.depth_m is not None else float("inf"),
        -obj.score,
    ))
    candidates = []
    labels = set()
    for obj in ordered:
        if obj.label in labels:
            continue
        candidates.append(obj)
        labels.add(obj.label)
        if len(candidates) == 9:
            break
    ids = {obj.track_id for obj in candidates}
    relations = [rel for rel in scene.relations if rel.first in ids and rel.second in ids
                 and (rel.nearer is not None or rel.horizontal is not None or rel.point_separation_m is not None)]
    return candidates, relations


def _choose(scene):
    candidates, relations = _candidates(scene)
    ids = [obj.track_id for obj in candidates]
    count = min(4, len(ids))
    fallback_objects = ids[:count]
    fallback_pair = next((rel.relation_id for rel in relations
                          if {rel.first, rel.second} <= set(fallback_objects) and rel.nearer is not None), 0)
    fallback = {"objects": fallback_objects, "relation": fallback_pair}
    if len(ids) <= 1:
        return fallback, "observations", None
    data = {"count": count, "objects": [{"id": obj.track_id, "label": obj.label, "view": obj.sector,
                         "height_in_view": obj.vertical, "depth_m": _rounded(obj.depth_m)} for obj in candidates],
            "relations": [{"id": rel.relation_id, "between": [rel.first, rel.second], "nearer": rel.nearer,
                           "first_is_on_the": rel.horizontal} for rel in relations]}
    return select_scene_facts(data, fallback)


def select_scene_facts(data, fallback, *, context_size=2048, timeout=15):
    """Let the language model choose supplied IDs while preserving measured facts."""
    ids = [item["id"] for item in data["objects"]]
    relations = {item["id"]: set(item["between"]) for item in data["relations"]}
    count = data["count"]
    if len(ids) <= 1:
        return fallback, "observations", None
    schema = {"type": "object", "required": ["objects", "relation"], "additionalProperties": False,
              "properties": {"objects": {"type": "array", "minItems": count, "maxItems": count,
                                         "items": {"type": "integer", "enum": ids}},
                             "relation": {"type": "integer", "enum": [0, *relations]}}}
    try:
        _ensure_server()
        output = _request("/api/chat", {"model": MODEL, "stream": False, "format": schema,
                          "messages": [{"role": "system", "content": PROMPT},
                                       {"role": "user", "content": json.dumps(data, separators=(",", ":"))}],
                          "options": {"temperature": 0, "num_predict": 70, "num_ctx": context_size}}, timeout=timeout)
        plan = json.loads(output["message"]["content"])
        objects = plan["objects"]
        if (not isinstance(objects, list) or len(objects) != count
                or any(type(item) is not int or item not in ids for item in objects)
                or len(set(objects)) != len(objects) or type(plan["relation"]) is not int):
            raise ValueError("The model returned an invalid object selection.")
        # Keep the most useful nearby observation in the overview even if the model drops it.
        if ids[0] not in objects:
            objects = [ids[0], *objects[:-1]]
        linked = {relation_id for relation_id, endpoints in relations.items() if endpoints <= set(objects)}
        # Only known IDs survive. A mismatched relation can still use evidence for the selected pair.
        requested = plan["relation"]
        relation = requested if requested == 0 or requested in linked else min(linked, default=0)
        return {"objects": objects, "relation": relation}, MODEL, None
    except (RuntimeError, OSError, ValueError, KeyError, TypeError):
        return fallback, "observations", "AI selection unavailable. Showing a description from the detections."


def select_scene_option(anchor, options, *, timeout=1.4):
    """Select one companion observation for a time-limited live description."""
    ids = [item["id"] for item in options]
    schema = {"type": "object", "properties": {"id": {"type": "integer", "enum": ids}},
              "required": ["id"], "additionalProperties": False}
    prompt = ("Choose one useful companion to the main visible object. Prefer a different direction or a nearby "
              "landmark. Return the ID of one supplied option as JSON.")
    try:
        _ensure_server()
        response = _request("/api/chat", {"model": MODEL, "stream": False, "format": schema,
                            "messages": [{"role": "system", "content": prompt},
                                         {"role": "user", "content": json.dumps({"main": anchor, "options": options},
                                                                               separators=(",", ":"))}],
                            "options": {"temperature": 0, "num_predict": 14, "num_ctx": 512}}, timeout=timeout)
        selected = json.loads(response["message"]["content"])["id"]
        if type(selected) is int and selected in ids:
            return selected, MODEL
    except (RuntimeError, OSError, ValueError, KeyError, TypeError):
        pass
    return None, "observations"


def _rounded(value):
    return max(0.5, round(value * 2) / 2) if value is not None else None


def _meters(value):
    rounded = _rounded(value)
    return f"{rounded:g} " + ("meter" if rounded == 1 else "meters")


def _join(items):
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def _object_group(objects, *, full):
    label, elevation = objects[0].label, objects[0].vertical
    description = object_phrase(label, len(objects))
    if full or elevation == "upper":
        description += {"upper": " high in view", "lower": " low in view"}.get(elevation, "")
    depths = [obj.camera_distance_m if obj.camera_distance_m is not None else obj.depth_m for obj in objects]
    known = [value for value in depths if value is not None]
    if not known:
        return description, ", depth unknown" if full else ""
    first, last = min(known), max(known)
    if _rounded(first) == _rounded(last):
        distance = f" at about {_meters(first)}"
    else:
        distance = f" at about {_rounded(first):g} to {_meters(last)}"
    if full and len(known) != len(depths):
        distance += f", depth unknown for {len(depths) - len(known)}"
    return description, distance


def _render(scene, plan, *, full=False, lead=""):
    if not plan["objects"]:
        return "I don't have a reliable object description for this part of the video."
    by_id = {obj.track_id: obj for obj in scene.objects}
    relation = next((rel for rel in scene.relations if rel.relation_id == plan["relation"]), None)
    sectors = defaultdict(dict)
    for track_id in plan["objects"]:
        item = by_id[track_id]
        sectors[item.sector].setdefault((item.label, item.vertical), []).append(item)
    sentences = [lead] if lead else []
    if any(by_id[track_id].depth_m is not None for track_id in plan["objects"]):
        sentences.append("Distances from the camera are approximate." if scene.calibrated
                         else "The depths in the camera view are estimates.")
    elif not lead:
        sentences.append("Here’s what’s in the camera view.")
    for region, groups in sectors.items():
        location = {"left": "On the left", "center": "Near the center", "right": "On the right"}[region]
        descriptions = []
        by_distance = defaultdict(list)
        for objects in groups.values():
            name, distance = _object_group(objects, full=full)
            if full:
                descriptions.append(name + distance)
            else:
                by_distance[distance].append(name)
        for distance, names in by_distance.items():
            qualifier = ""
            if distance and len(names) > 1:
                qualifier = ", both" if len(names) == 2 else ", all"
            descriptions.append(_join(names) + qualifier + distance)
        sentences.append(f"{location}, I see {_join(descriptions)}.")
    if relation is not None:
        a, b = by_id[relation.first], by_id[relation.second]
        if relation.point_separation_m is not None:
            gap = ("less than half a meter" if relation.point_separation_m < 0.5
                   else f"about {_meters(relation.point_separation_m)}")
            sentences.append(f"The estimated points on the {a.label} and {b.label} are {gap} apart.")
        elif relation.nearer is not None and a.sector == b.sector:
            near, far = (a, b) if relation.nearer == a.track_id else (b, a)
            sentences.append(f"The {near.label} appears closer than the {far.label}.")
    return " ".join(sentences)


@lru_cache(maxsize=1)
def _load_voice():
    from piper import PiperVoice

    return PiperVoice.load(VOICE)


def synthesize(text):
    buffer = BytesIO()
    with wave.open(buffer, "wb") as audio:
        _load_voice().synthesize_wav(text, audio)
    return buffer.getvalue()


def narrate_snapshot(snapshot, intrinsics=None, *, voice=True, full=False):
    height, width = snapshot.frame.shape[:2]
    context = build_scene(snapshot.seconds, width, height, snapshot.objects, intrinsics)
    if full:
        order = {"center": 0, "left": 1, "right": 2}
        objects = sorted(context.objects, key=lambda obj: (order[obj.sector], obj.depth_m or float("inf")))
        plan, provider, status = {"objects": [obj.track_id for obj in objects], "relation": 0}, "observations", None
    else:
        plan, provider, status = _choose(context)
    focus = next((obj.label for obj in context.objects if obj.track_id == snapshot.motion_focus), None)
    text = _render(context, plan, full=full, lead=describe_view_motion(snapshot.view_motion, focus))
    facts = context.as_dict()
    if snapshot.view_motion is not None:
        facts["view_motion"] = {**asdict(snapshot.view_motion), "focus_track_id": snapshot.motion_focus}
    audio = None
    if voice:
        try:
            audio = synthesize(f"At {int(context.seconds)} seconds. {text}")
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            voice_status = f"Neural voice unavailable. Using Windows speech. {exc}"
            status = f"{status} {voice_status}" if status else voice_status
    return SceneNarration(context.seconds, text, audio, facts, plan, provider, status, full)
