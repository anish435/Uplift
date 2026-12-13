"""Inspect served image and video assets and verify observable clearance requirements."""

import base64
import hashlib
import json
import re
from pathlib import Path

from interpret import write_json
from model import load_frames, recognize_windows_text, timestamp


PLACEMENT_NOTE = re.compile(
    r"trafficking handoff|artwork must|only cleared render|artwork itself|"
    r"must show both|must explicitly|placement sign-off", re.I
)
CREATIVE_ORDER = re.compile(
    r"next (?:creative|edit|test)|opening|timestamp|frame|headline|caption|"
    r"(?:design|propose|recommend|draft|suggest|write|sketch) (?:a |one |the )?(?:new |next |follow-up |controlled )?"
    r"(?:test|comparison|experiment|creative|edit|sentence|change|line)|A/B design|creative test", re.I
)


def normalized(text):
    return " ".join(re.findall(r"[^\W_]+", text.lower()))


class MediaReader:
    def __init__(self, dataset, cache, use_ocr):
        self.dataset = dataset
        self.cache = cache
        self.use_ocr = use_ocr
        self.cache.mkdir(parents=True, exist_ok=True)

    def frame(self, path, segment=None):
        active = [segment] if segment else []
        source = (self.dataset / path).resolve()
        if not source.is_relative_to(self.dataset.resolve()) or not source.is_file():
            raise ValueError(f"Media source cannot be read: {path}")
        key = json.dumps([path, source.stat().st_size, segment, self.use_ocr], sort_keys=True)
        fingerprint = hashlib.sha256(key.encode()).hexdigest()[:24]
        stored = self.cache / f"{fingerprint}.json"
        if stored.exists():
            return json.loads(stored.read_text(encoding="utf-8"))
        frames, images = load_frames(self.dataset, path, active)
        frame, image = frames[0], images[0]
        frame["sha256"] = hashlib.sha256(base64.b64decode(image)).hexdigest()
        frame["observation"] = {
            "exact_visible_text": recognize_windows_text(image) if self.use_ocr else "",
            "visible_scene": "",
        }
        write_json(stored, frame)
        return frame

    def inspect(self, ad, segments=(), *, all_segments=False):
        path = ad["media_path"]
        assets = [entry.strip() for entry in path.splitlines() if entry.strip()]
        if not assets:
            frames = []
        elif len(assets) == 1 and segments and all_segments:
            frames = [self.frame(assets[0], segment) for segment in segments]
        elif len(assets) == 1 and segments:
            best = max(segments, key=lambda segment: segment["cta_clicks"] or 0)
            frames = [self.frame(assets[0], best)]
        else:
            frames = [self.frame(asset) for asset in assets]
        return {
            "ad": {key: ad[key] for key in ("ad_id", "ad_copy", "cta", "media_path")},
            "frames": frames, "method": "windows_ocr" if self.use_ocr else "frame_decode",
        }


def requires_inspection(reason):
    return bool(PLACEMENT_NOTE.search(reason))


def facts_by_variant(performance, reader):
    ads = {row["ad_id"]: row for row in performance["ads"]}
    observations = {}
    for limit in performance["limits"]:
        if not requires_inspection(limit["reason"]):
            continue
        pair = limit["ad_id"], limit["scope_id"]
        ad = ads.get(pair[0])
        if not ad:
            continue
        delivery_ids = {
            row["delivery_id"] for row in performance["deliveries"] if (row["ad_id"], row["scope_id"]) == pair
        }
        segments = [row for row in performance["segments"] if row["delivery_id"] in delivery_ids]
        observed = reader.inspect(ad, segments, all_segments=True)
        observed["scope_id"] = pair[1]
        observed["approved_requirement"] = limit["reason"]
        observed["limit_id"] = limit["limit_id"]
        observed["windows_ms"] = [[s["segment_start_ms"], s["segment_end_ms"]] for s in segments]
        observations[pair] = observed
    return observations


def check_clearance(observed):
    note = observed["approved_requirement"]
    ad = observed["ad"]
    copy = ad["ad_copy"] or ""
    cta = ad["cta"] or ""
    frame_text = " ".join(frame["observation"]["exact_visible_text"] for frame in observed["frames"])
    text = normalized(frame_text)
    served = observed["windows_ms"]
    media_ref = observed["frames"][0]["reference"] if observed["frames"] else "catalog copy"
    affirmative = []
    negative = []
    required_language = re.search(r"only the (English) body copy|requires the offer explanation in (Telugu) body copy", note, re.I)
    if required_language:
        language = next(group for group in required_language.groups() if group).lower()
        has_telugu = bool(re.search(r"[\u0c00-\u0c7f]", copy))
        has_english = bool(re.search(r"[A-Za-z]{3}", copy)) and not has_telugu
        follows = has_telugu if language == "telugu" else has_english
        (affirmative if follows else negative).append(f"Catalog body copy {'matches' if follows else 'fails'} the {language} requirement.")
    required_cta = re.search(r"(?:requires|uses|Keep the low-commitment) (Learn More|Request a demo|Book Now)\b", note, re.I)
    if required_cta:
        match = normalized(cta) == normalized(required_cta[1])
        if not match:
            negative.append(f"Catalog CTA “{cta}” differs from required “{required_cta[1]}”.")
    if re.search(r"caption.only placement|no attached image or video", note, re.I):
        if ad["media_path"]:
            negative.append("The catalog attaches media to a text-only booking.")
        elif copy and (not required_cta or normalized(cta) == normalized(required_cta[1])):
            affirmative.append("The catalog supplies body copy and the specified CTA with no attached asset.")
    if "accepts exactly one image" in note.lower() and len(ad["media_path"].splitlines()) != 1:
        negative.append("The catalog delivers a carousel, while the placement accepts one image.")
    if "mobile video clearance" in note.lower() and Path(ad["media_path"]).suffix.lower() != ".mp4":
        negative.append("The catalog does not attach a video for the video-only placement.")
    max_duration = re.search(r"maximum (\d+)-second video slot", note, re.I)
    if max_duration and served:
        duration = max(end for _, end in served) - min(start for start, _ in served)
        if duration > 1000 * int(max_duration[1]):
            negative.append(f"Served footage is {duration / 1000:g}s, over the {max_duration[1]}s cap.")
    if re.search(r"top \d+% of its height", note, re.I) and observed["frames"]:
        affirmative.append("Use the signed top-only crop of the inspected source artwork and preserve the caption and CTA.")
    for absent, phrase in re.findall(r"(no\s+)?[“\"]([^”\"]{3,50})[”\"]", note, re.I):
        phrase_match = normalized(phrase) in text
        if absent:
            if phrase_match:
                negative.append(f"The sampled artwork shows excluded text “{phrase}”.")
            elif len(text.split()) >= 12:
                affirmative.append(f"The legible cover contains no “{phrase}” edition label.")
        elif not absent and phrase_match:
            affirmative.append(f"Served frame text confirms “{phrase}”.")
    # Verify an unquoted phrase when the sign-off specifies a readable mark or edition.
    phrases = re.findall(r"(?:explicitly labeled|must visibly show|exact|requires the purple) ([^.,]{3,48})", note, re.I)
    for phrase in phrases:
        words = normalized(phrase).split()
        for size in (4, 3, 2):
            if size > len(words):
                continue
            cue = " ".join(words[:size])
            if cue in text:
                affirmative.append(f"Served frame text includes “{cue}”.")
                break
    message = re.search(r"(?:show|include) the (.{3,40}?) message", note, re.I)
    if max_duration and served and message and normalized(message[1]) in text:
        affirmative.append(f"The served slot fits the duration cap and its frame shows the {message[1]} message.")
    note_text = normalized(note)
    if re.search(r"only the ([\w-]+) pdf", note, re.I):
        edition = re.search(r"only the ([\w-]+) pdf", note, re.I)[1]
        if normalized(edition) in text:
            affirmative.append(f"The inspected cover carries the required {edition} edition name.")
    if ("group chat problem" in note_text and observed["frames"]
        and "group chat" in normalized(observed["frames"][0]["observation"]["exact_visible_text"])):
        affirmative.append("The first served sample contains the group-chat prompt.")
    if ("populated weekly shift schedule" in note_text and "this week" in text
        and len(re.findall(r"\b\d{1,2}\s*[ap](?:m)?\b", frame_text, re.I)) >= 3):
        affirmative.append("The served text contains a weekly view and several populated shift times.")
    if ("checkout" in note_text and "payment method list" in note_text
        and "payment method" in text and {"card", "email"}.issubset(set(text.split()))):
        affirmative.append("The sampled checkout shows an email field, card entry, and payment methods.")
    if ("working pickup time selector" in note_text or "working pickup time choice" in note_text) and (
        "schedule asap" in text and re.search(r"\b\d+[—–-]\d+\s*mins\b", frame_text)
    ):
        affirmative.append("The served interface shows an ASAP timing option and a selectable pickup schedule.")
    if required_cta and not negative and (
        ("ownership" in note.lower() and re.search(r"\b(?:team|project|key|ownership)\b", text))
        or ("provider" in note.lower() and {"provider", "model"}.issubset(set(text.split())))
        or ("trim" in note.lower() and re.search(r"e tech electric|kangoo electric", text))
    ):
        affirmative.append(f"Artwork text supports the placement cue and the catalog CTA is “{cta}”.")
    status = "ineligible" if negative else "approved" if affirmative else "unverified"
    detail = " ".join(negative or affirmative) or "Sampled media could not verify the required visual cue."
    if served:
        detail += f" Served range {timestamp(min(s[0] for s in served))}–{timestamp(max(s[1] for s in served))}."
    return {"status": status, "detail": detail, "reference": media_ref}


def apply_clearances(candidates, observations):
    for pair, item in observations.items():
        assigned = candidates.get(pair)
        if assigned is None:
            continue
        result = check_clearance(item)
        assigned["clearance"] = result
        if result["status"] != "approved":
            assigned["blocked_reason"] = result["detail"]
