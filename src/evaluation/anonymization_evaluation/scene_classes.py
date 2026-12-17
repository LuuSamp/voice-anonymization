"""SONYC / soundbank taxonomy class names for scene multi-hot refs.

Order is the SceneTagger score vector order. Names match human-readable
labels emitted by ``SonycPresenceIndex`` / catalog ``background`` + ``interferers``.
"""

from __future__ import annotations

# Coarse + common fine display names seen on catalog items. Extend only when
# catalog label vocabulary grows; keep order stable across exports.
SONYC_SCENE_CLASS_NAMES: tuple[str, ...] = (
    "engine",
    "machinery-impact",
    "non-machinery-impact",
    "powered-saw",
    "alert-signal",
    "music",
    "human-voice",
    "dog",
    "small-sounding-engine",
    "medium-sounding-engine",
    "large-sounding-engine",
    "rock-drill",
    "jackhammer",
    "hoe-ram",
    "pile-driver",
    "car-horn",
    "car-alarm",
    "siren",
    "reverse-beeper",
    "stationary-music",
    "mobile-music",
    "ice-cream-truck",
    "person-or-small-group-talking",
    "person-or-small-group-shouting",
    "large-crowd",
    "amplified-speech",
    "dog-barking-or-whining",
)
