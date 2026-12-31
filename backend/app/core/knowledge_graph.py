"""Continuity knowledge graph: what earlier episodes established.

Purpose: long series. Instead of resending old scripts to the LLM, each episode's
approved objects are recorded as facts, and later episodes get only the facts that
matter to their story, within a token budget.

This module is the pure logic: reading facts out of approved objects, and compiling
them into a short prompt section. No LLM is used for either, so the graph itself
costs no tokens. Storage is in ``app.services.knowledge_graph_service``.

A fact is one observed value of an (entity, predicate) pair in an episode. The value
at episode N is the latest one observed before it. Changing a predicate in
``HARD_PREDICATES`` is a continuity conflict to resolve; others may change freely.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from app.domain.production import (
    CharacterSpec,
    CinematicScript,
    LocationSpec,
    PropSpec,
    VisualBible,
)
from app.domain.video_gen_prompt import CharacterVideoPrompt

HARD_PREDICATES = {
    "identity_description",
    "immutable_traits",
    "geography",
    "landmarks",
    "materials",
}
# Asset links and job state belong to one project, not to the story.
_PROJECT_FIELDS = {
    "entity_id",
    "name",
    "reference_status",
    "provider_job_id",
    "preview_url",
    "character_sheet_url",
    "angle_grid_url",
    "map_url",
    "sheet_url",
}
SPEC_MODELS = {"character": CharacterSpec, "location": LocationSpec, "prop": PropSpec}
VISUAL_BIBLE_KEY = "visual_bible"

# Predicates shown to the LLM, with short labels.
_LABELS = {
    "narrative_role": "role",
    "story_function": "role",
    "identity_description": "looks",
    "immutable_traits": "fixed",
    "wardrobe_states": "wardrobe",
    "geography": "layout",
    "landmarks": "landmarks",
    "lighting_states": "lighting",
    "materials": "materials",
    "continuity_states": "condition",
    "last_seen": "last seen",
}


@dataclass
class Observation:
    """One entity as an episode established it."""

    type: str  # character | location | prop | style | episode
    key: str
    name: str
    facts: dict[str, Any] = field(default_factory=dict)


@dataclass
class Observations:
    entities: list[Observation] = field(default_factory=list)
    # Pairs of entity keys that share a scene.
    links: set[tuple[str, str]] = field(default_factory=set)


@dataclass
class EntityState:
    """An entity as it stands before the current episode."""

    type: str
    key: str
    name: str
    facts: dict[str, Any]
    last_episode: int
    # predicate -> "ep 1: old value -> ep 3: new value"
    conflicts: dict[str, str] = field(default_factory=dict)


@dataclass
class Canon:
    """The part of the graph that one LLM call needs."""

    text: str = ""
    tokens: int = 0
    # Entities listed in ``text``, by key.
    entities: dict[str, EntityState] = field(default_factory=dict)
    # Every key used in the series, so that new entities get different ones.
    keys: set[str] = field(default_factory=set)
    visual_bible: VisualBible | None = None

    def specs(self) -> dict[str, CharacterSpec | LocationSpec | PropSpec]:
        """Listed entities complete enough to be reused without redescribing them."""
        specs = {}
        for key, entity in self.entities.items():
            model = SPEC_MODELS.get(entity.type)
            if model is None:
                continue
            try:
                specs[key] = model.model_validate(
                    {**entity.facts, "entity_id": key, "name": entity.name}
                )
            except ValueError:
                continue  # Recorded by the audio pipeline, which has fewer details.
        return specs


def estimate_tokens(text: str) -> int:
    """Provider-independent estimate. Counts bytes so Indic scripts are not undercounted."""
    return math.ceil(len(text.encode("utf-8")) / 3.5)


def entity_key(prefix: str, name: str) -> str:
    slug = re.sub(r"[\W_]+", "_", name.lower()).strip("_")
    return f"{prefix}_{slug[:80] or 'unnamed'}"


def normalize_name(name: str) -> str:
    return re.sub(r"^the\s+", "", " ".join(name.casefold().split()))


def _episode(title: str, **facts: Any) -> Observation:
    return Observation(
        "episode", "episode", title, {k: v for k, v in facts.items() if v}
    )


# --- Reading facts out of approved objects ---------------------------------


def observe_cinematic(
    script: CinematicScript,
    specs: Iterable[CharacterSpec | LocationSpec | PropSpec],
    visual_bible: VisualBible | None,
) -> Observations:
    types = {model: name for name, model in SPEC_MODELS.items()}
    result = Observations()
    keys: dict[str, str] = {}
    for spec in specs:
        facts = spec.model_dump(mode="json", exclude=_PROJECT_FIELDS)
        result.entities.append(
            Observation(types[type(spec)], spec.entity_id, spec.name, facts)
        )
        keys[normalize_name(spec.name)] = spec.entity_id
    by_key = {item.key: item for item in result.entities}

    for beat in script.beats:
        names = [*beat.character_names, beat.location_name or "", *beat.prop_names]
        present = {keys[n] for n in map(normalize_name, names) if n in keys}
        for key in present:
            if by_key[key].type == "character":
                by_key[key].facts["last_seen"] = {
                    "location": beat.location_name,
                    "state": beat.emotional_state,
                    "action": beat.action,
                }
        result.links |= {(a, b) for a in present for b in present if a < b}

    last = script.beats[-1]
    result.entities.append(
        _episode(
            script.title,
            logline=script.logline,
            ending=f"{last.action} ({last.emotional_state})",
            continuity_facts=script.continuity_facts,
        )
    )
    if visual_bible:
        result.entities.append(
            Observation(
                "style",
                VISUAL_BIBLE_KEY,
                "Visual bible",
                visual_bible.model_dump(mode="json"),
            )
        )
    return result


def observe_screenplay(screenplay: dict[str, Any]) -> Observations:
    result = Observations()
    found: dict[str, Observation] = {}
    scenes = screenplay.get("scenes") or []
    for scene in scenes:
        location = (scene.get("location") or "").strip()
        present = []
        if location:
            present.append(("location", "loc", location))
        speakers = {
            (line.get("character_name") or "").strip()
            for line in scene.get("dialogue") or []
        }
        present += [
            ("character", "char", name)
            for name in speakers
            if name and normalize_name(name) != "narrator"
        ]
        keys = set()
        for type_, prefix, name in present:
            key = entity_key(prefix, normalize_name(name))
            item = found.setdefault(key, Observation(type_, key, name))
            keys.add(key)
            if type_ == "character":
                item.facts["last_seen"] = {
                    "location": location or None,
                    "state": scene.get("emotional_arc"),
                    "action": scene.get("narrative_purpose"),
                }
        result.links |= {(a, b) for a in keys for b in keys if a < b}
    result.entities = list(found.values())
    if scenes:
        result.entities.append(
            _episode(
                screenplay.get("title") or "Untitled",
                logline=(screenplay.get("analysis") or {}).get("emotional_arc_summary"),
                ending=scenes[-1].get("narrative_purpose"),
            )
        )
    return result


def observe_video_characters(characters: list[dict[str, Any]]) -> Observations:
    """Looks that the video prompt agent settled on."""
    result = Observations()
    for item in characters:
        facts = {
            "narrative_role": item.get("role"),
            "identity_description": item.get("appearance"),
            "immutable_traits": [
                *(item.get("immutable_traits") or []),
                *(item.get("distinguishing_features") or []),
            ],
            "wardrobe_states": [item["wardrobe"]] if item.get("wardrobe") else None,
            "prohibited_drift": item.get("prohibited_changes"),
            "consistency_prompt": item.get("consistency_prompt"),
        }
        result.entities.append(
            Observation(
                "character",
                entity_key("char", normalize_name(item["name"])),
                item["name"],
                {k: v for k, v in facts.items() if v},
            )
        )
    return result


def known_video_characters(canon: Canon) -> list[CharacterVideoPrompt]:
    """Video prompts of listed characters whose look is already settled."""
    return [
        CharacterVideoPrompt(
            character_id=item.key.removeprefix("char_"),
            name=item.name,
            role=item.facts.get("narrative_role"),
            appearance=item.facts["identity_description"],
            consistency_prompt=item.facts.get("consistency_prompt")
            or f"Same {item.name} in every shot: {item.facts['identity_description']}",
            wardrobe=", ".join(item.facts.get("wardrobe_states") or []) or None,
            immutable_traits=item.facts.get("immutable_traits") or [],
            prohibited_changes=item.facts.get("prohibited_drift") or [],
        )
        for item in canon.entities.values()
        if item.type == "character" and item.facts.get("identity_description")
    ]


# --- Retrieval -------------------------------------------------------------


def _mentions(name: str, text: str) -> bool:
    return bool(name) and bool(
        re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text)
    )


def _is_mentioned(entity: EntityState, text: str) -> bool:
    name = normalize_name(entity.name)
    if _mentions(name, text):
        return True
    # Stories often use only part of a character's name.
    return entity.type == "character" and any(
        len(part) > 2 and _mentions(part, text) for part in name.split()
    )


def _show(value: Any) -> str:
    if isinstance(value, dict):
        return ", ".join(str(item) for item in value.values() if item)
    if isinstance(value, list):
        return ", ".join(map(str, value))
    return str(value)


def _entity_line(entity: EntityState, *, short: bool = False) -> str:
    details = [
        f"{label}: {_show(entity.facts[predicate])}"
        for predicate, label in _LABELS.items()
        if entity.facts.get(predicate)
    ]
    if short:
        details = [item[:120] for item in details[:1]]
    details += [f"UNRESOLVED {key}: {text}" for key, text in entity.conflicts.items()]
    head = f"- [{entity.key}] {entity.name} ({entity.type}, ep {entity.last_episode})"
    return f"{head}: {'; '.join(details)}" if details else head


def _episode_line(entity: EntityState) -> str:
    facts = entity.facts
    parts = [_show(facts.get("logline") or "")]
    if facts.get("ending"):
        parts.append(f"Ends: {facts['ending']}")
    if facts.get("continuity_facts"):
        parts.append(f"Facts: {_show(facts['continuity_facts'])}")
    return f"- Ep {entity.last_episode} \"{entity.name}\": {' '.join(filter(None, parts))}"


def compile_canon(
    entities: list[EntityState],
    links: dict[tuple[str, str], list[int]],
    text: str,
    budget: int,
) -> Canon:
    """Pick what matters to ``text`` and write it out within ``budget`` tokens.

    ``links`` maps pairs of entity keys to the episodes in which they shared a scene.
    Priority: the previous episode, everything ``text`` names, earlier episodes those
    entities were in, then the entities most connected to them.
    """
    canon = Canon(keys={item.key for item in entities if item.type != "episode"})
    for item in entities:
        if item.key == VISUAL_BIBLE_KEY:
            try:
                canon.visual_bible = VisualBible.model_validate(item.facts)
            except ValueError:
                pass
    episodes = sorted(
        (item for item in entities if item.type == "episode"),
        key=lambda item: -item.last_episode,
    )
    world = sorted(
        (item for item in entities if item.type in SPEC_MODELS),
        key=lambda item: (-item.last_episode, item.key),
    )
    haystack = text.casefold()
    # A story that names nobody still continues from the latest cast.
    named = [item for item in world if _is_mentioned(item, haystack)] or [
        item for item in world if item.last_episode == world[0].last_episode
    ]
    named_keys = {item.key for item in named}
    weight: dict[str, int] = {}
    related_episodes: set[int] = set()
    for pair, seen in links.items():
        if named_keys & set(pair):
            related_episodes.update(seen)
            for key in set(pair) - named_keys:
                weight[key] = weight.get(key, 0) + len(seen)
    neighbours = sorted(
        (item for item in world if item.key in weight),
        key=lambda item: -weight[item.key],
    )

    lines: dict[str, list[str]] = {"EPISODES": [], "ESTABLISHED": []}
    remaining = budget - 10  # Section titles.

    def add(section: str, line: str) -> bool:
        nonlocal remaining
        cost = estimate_tokens(line + "\n")
        if cost > remaining:
            return False
        remaining -= cost
        lines[section].append(line)
        return True

    if episodes:
        add("EPISODES", _episode_line(episodes[0]))
    for item in named:
        if add("ESTABLISHED", _entity_line(item)) or add(
            "ESTABLISHED", _entity_line(item, short=True)
        ):
            canon.entities[item.key] = item
    for item in episodes[1:]:
        if item.last_episode in related_episodes and not add(
            "EPISODES", _episode_line(item)
        ):
            break
    for item in neighbours:
        if not add("ESTABLISHED", _entity_line(item, short=True)):
            break
        canon.entities[item.key] = item

    canon.text = "\n".join(
        "\n".join([f"{title}:", *body]) for title, body in lines.items() if body
    )
    canon.tokens = estimate_tokens(canon.text)
    return canon


def relevant_passages(story: str, names: Iterable[str], budget: int) -> str:
    """The parts of ``story`` about ``names``, in order, within ``budget`` tokens.

    A story that already fits is returned unchanged.
    """
    if estimate_tokens(story) <= budget:
        return story
    sentences = [
        item.strip()
        for item in re.split(r"(?<=[.!?।])\s+|\n+", story)
        if item.strip()
    ]
    passages = [" ".join(sentences[i : i + 3]) for i in range(0, len(sentences), 3)]
    terms = {normalize_name(name) for name in names} - {""}
    terms |= {part for term in terms for part in term.split() if len(part) > 3}
    seen: set[str] = set()
    scores = []
    for index, passage in enumerate(passages):
        folded = passage.casefold()
        found = {term for term in terms if _mentions(term, folded)}
        # First appearances carry most of the description.
        scores.append((-(len(found) + 3 * len(found - seen)), index))
        seen |= found
    chosen = []
    for _, index in sorted(scores):
        cost = estimate_tokens(passages[index] + "\n")
        if cost <= budget:
            budget -= cost
            chosen.append(index)
    return "\n".join(passages[index] for index in sorted(chosen))


def compact_json(value: Any) -> str:
    """JSON for prompts: no indentation, and no \\u escapes for non-Latin text."""
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False, default=str)
