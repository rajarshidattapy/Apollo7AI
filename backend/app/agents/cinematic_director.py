from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Generic, Literal, TypeVar

from pydantic import BaseModel, Field, model_validator

from app.config import settings
from app.core.knowledge_graph import Canon, compact_json, normalize_name, relevant_passages
from app.domain.production import (
    CharacterSpec,
    CinematicProjectCreate,
    CinematicScript,
    CreativeBrief,
    LocationSpec,
    PropSpec,
    VisualBible,
)
from app.integrations.llm.client import is_llm_configured
from app.integrations.llm.structured_output import complete_structured

T = TypeVar("T", bound=BaseModel)

BRIEF_PROMPT_VERSION = "cinematic_brief_v1"
SCRIPT_PROMPT_VERSION = "cinematic_script_v1"
WORLD_PROMPT_VERSION = "cinematic_world_v3"
EPISODE_WORLD_PROMPT_VERSION = "cinematic_episode_world_v1"
REVISION_PROMPT_VERSION = "cinematic_revision_v1"


class WorldDraft(BaseModel):
    characters: list[CharacterSpec] = Field(min_length=1, max_length=8)
    locations: list[LocationSpec] = Field(min_length=1, max_length=8)
    props: list[PropSpec] = Field(default_factory=list, max_length=12)
    visual_bible: VisualBible

    @model_validator(mode="after")
    def validate_unique_entities(self) -> WorldDraft:
        values = [*self.characters, *self.locations, *self.props]
        ids = [item.entity_id for item in values]
        if len(ids) != len(set(ids)):
            raise ValueError("World entity IDs must be unique.")
        return self

    # Compatibility helpers keep callers concise while the production model is
    # now correctly plural.
    @property
    def character(self) -> CharacterSpec:
        return self.characters[0]

    @property
    def location(self) -> LocationSpec:
        return self.locations[0]

    @property
    def prop(self) -> PropSpec:
        if not self.props:
            raise ValueError("This world has no recurring prop.")
        return self.props[0]


class StateChange(BaseModel):
    field: Literal["wardrobe_states", "lighting_states", "continuity_states"]
    values: list[str]


class ReusedEntity(BaseModel):
    entity_id: str
    changes: list[StateChange] = Field(default_factory=list)


class EpisodeWorldDraft(BaseModel):
    """The world of a later episode: known entities by ID, only new ones in full."""

    reused: list[ReusedEntity] = Field(default_factory=list)
    characters: list[CharacterSpec] = Field(default_factory=list)
    locations: list[LocationSpec] = Field(default_factory=list)
    props: list[PropSpec] = Field(default_factory=list)


class DirectorDraft(BaseModel, Generic[T]):
    value: T
    model: str
    prompt_version: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_ms: int = 0
    fallback: bool = False
    warning: str | None = None

    def metadata(self) -> dict[str, str | int | bool | None]:
        return {
            "model": self.model,
            "prompt_version": self.prompt_version,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "latency_ms": self.latency_ms,
            "fallback": self.fallback,
            "warning": self.warning,
        }


CANON_RULE = (
    " series_canon lists what earlier episodes established. Keep it true, use its "
    "exact names, and continue from the previous episode's ending."
)


def _with_canon(prompt: dict, canon: Canon) -> str:
    return compact_json(
        {**prompt, "series_canon": canon.text} if canon.text else prompt
    )


class CinematicDirector:
    async def draft_brief(
        self,
        data: CinematicProjectCreate,
        fallback: Callable[[], CreativeBrief],
        canon: Canon = Canon(),
    ) -> DirectorDraft[CreativeBrief]:
        return await self._complete_or_fallback(
            system_prompt=(
                "You are the development director for a short cinematic film. "
                "Turn the supplied story idea into a precise creative contract. "
                "Preserve concrete story facts; do not replace the premise with a "
                "generic film. The logline must name the protagonist, objective, "
                "obstacle, and stakes. The three story-spine entries must be setup, "
                "irreversible choice, and emotional resolution. Design for exactly "
                f"{data.target_duration_seconds} seconds, 16:9, live-action cinematic "
                "clarity, and a small continuity-safe cast. State assumptions rather "
                "than inventing uncertain user facts."
                + (CANON_RULE if canon.text else "")
            ),
            user_prompt=_with_canon(
                data.model_dump(mode="json", exclude={"continues_project_id"}), canon
            ),
            output_model=CreativeBrief,
            prompt_version=BRIEF_PROMPT_VERSION,
            fallback=fallback,
        )

    async def draft_script(
        self,
        *,
        brief: CreativeBrief,
        story: str,
        fallback: Callable[[], CinematicScript],
        canon: Canon = Canon(),
    ) -> DirectorDraft[CinematicScript]:
        return await self._complete_or_fallback(
            system_prompt=(
                "You are a screenwriter and editor creating a four-to-eight-beat "
                "cinematic short. Every beat must be filmable as one continuous shot with one "
                "primary visible action. Use only facts supported by the story and "
                "approved brief. Build threshold, pressure, choice, consequence, and "
                "afterimage. Beat durations must be positive, no more than 12 seconds, "
                f"and sum exactly to {brief.duration_seconds} seconds. Narration must "
                "be concise enough to perform within its beat. Keep continuity facts "
                "concrete: identity, wardrobe, geography, screen direction, and prop "
                "state. For each beat, list every visible named character in "
                "character_names, the visible location in location_name, and every "
                "recurring visible object in prop_names. Dialogue entries use keys "
                "speaker and text and preserve exact words."
                + (CANON_RULE if canon.text else "")
            ),
            user_prompt=_with_canon(
                {
                    "approved_brief": brief.model_dump(mode="json"),
                    "source_story": story,
                },
                canon,
            ),
            output_model=CinematicScript,
            prompt_version=SCRIPT_PROMPT_VERSION,
            fallback=fallback,
        )

    async def draft_world(
        self,
        *,
        brief: CreativeBrief,
        script: CinematicScript,
        story: str,
        fallback: Callable[[], WorldDraft],
    ) -> DirectorDraft[WorldDraft]:
        result = await self._complete_or_fallback(
            system_prompt=(
                "You are a production designer and casting director for a cinematic "
                "short. Create a reusable production library containing every named "
                "on-screen character, every distinct location, every recurring or "
                "continuity-critical prop, and one coherent visual bible. "
                "Derive them from the source and approved script, never from generic "
                "genre shorthand. Descriptions must be visual and reusable by image "
                "and video generation systems. Lock identity, wardrobe, geography, "
                "landmarks, material details, lighting states, and prohibited drift. "
                "Use stable lowercase entity IDs prefixed char_, loc_, and prop_. "
                "Include only entities that appear or materially affect the film. "
                "Avoid copyrighted characters, celebrities, logos, and gratuitous "
                "neon science-fiction styling."
            ),
            user_prompt=compact_json(
                {
                    "approved_brief": brief.model_dump(mode="json"),
                    "approved_script": script.model_dump(mode="json"),
                    "source_passages": self._world_passages(script, story),
                }
            ),
            output_model=WorldDraft,
            prompt_version=WORLD_PROMPT_VERSION,
            fallback=fallback,
        )
        self._normalize_world_ids(result.value)
        return result

    async def draft_episode_world(
        self,
        *,
        script: CinematicScript,
        story: str,
        canon: Canon,
    ) -> DirectorDraft[WorldDraft]:
        """Draft a later episode's world without redescribing what is already known.

        ``canon`` must have a visual bible and at least one reusable entity.
        """
        specs = canon.specs()
        known = {normalize_name(spec.name) for spec in specs.values()}
        new_names = {
            normalize_name(name): name
            for name in self._script_names(script)
            if name and normalize_name(name) not in known
        }

        def described(draft: EpisodeWorldDraft) -> set[str]:
            return {
                normalize_name(item.name)
                for item in (*draft.characters, *draft.locations, *draft.props)
            }

        prompt = {
            "approved_script": script.model_dump(mode="json"),
            "source_passages": self._world_passages(script, story),
            "reusable_ids": sorted(specs),
            "must_describe": list(new_names.values()),
        }
        request = dict(
            system_prompt=(
                "You are the production designer of a continuing series. Decide what "
                "the approved script needs on screen. In reused, list every entity "
                "from reusable_ids that appears; never describe it again. Add changes "
                "only where the script changes its wardrobe, lighting or condition, "
                "with the complete new list of states. In characters, locations and "
                "props, describe every name in must_describe, spelled exactly as "
                "given, plus any other new recurring or continuity-critical prop. "
                "Never describe an entity from reusable_ids there. Make descriptions visual and concrete: "
                "identity, wardrobe, geography, landmarks, materials, lighting states "
                "and prohibited drift. Use stable lowercase entity IDs prefixed char_, "
                "loc_ and prop_. Avoid copyrighted characters, celebrities and logos."
            ),
            output_model=EpisodeWorldDraft,
            prompt_version=EPISODE_WORLD_PROMPT_VERSION,
            fallback=EpisodeWorldDraft,
        )
        result = await self._complete_or_fallback(
            user_prompt=_with_canon(prompt, canon), **request
        )
        missing = new_names.keys() - described(result.value)
        if missing and not result.fallback:
            # Models sometimes skip a new name. Ask once more, for those only.
            prompt["must_describe"] = [new_names[name] for name in sorted(missing)]
            retry = await self._complete_or_fallback(
                user_prompt=_with_canon(prompt, canon), **request
            )
            for kind in ("characters", "locations", "props"):
                getattr(result.value, kind).extend(
                    item
                    for item in getattr(retry.value, kind)
                    if normalize_name(item.name) in missing
                )
            for count in ("input_tokens", "output_tokens"):
                setattr(
                    result,
                    count,
                    (getattr(result, count) or 0) + (getattr(retry, count) or 0),
                )
            missing -= described(result.value)
            if missing:
                names = ", ".join(new_names[name] for name in sorted(missing))
                result.warning = f"Not described: {names}"
        world = self._merge_world(result.value, script, canon)
        return DirectorDraft[WorldDraft](
            **{**result.model_dump(exclude={"value"}), "value": world}
        )

    @staticmethod
    def _script_names(script: CinematicScript) -> list[str]:
        return [
            name
            for beat in script.beats
            for name in (
                *beat.character_names,
                beat.location_name or "",
                *beat.prop_names,
            )
        ]

    @classmethod
    def _world_passages(cls, script: CinematicScript, story: str) -> str:
        """The script already tells the story; the source only adds descriptions."""
        return relevant_passages(
            story, cls._script_names(script), settings.kg_context_token_budget
        )

    @classmethod
    def _merge_world(
        cls, draft: EpisodeWorldDraft, script: CinematicScript, canon: Canon
    ) -> WorldDraft:
        specs = canon.specs()
        by_name = {normalize_name(spec.name): key for key, spec in specs.items()}
        changes = {
            item.entity_id: item.changes
            for item in draft.reused
            if item.entity_id in specs
        }
        # Anything the script or the draft names again is the same entity.
        for name in (
            *cls._script_names(script),
            *(
                item.name
                for item in (*draft.characters, *draft.locations, *draft.props)
            ),
        ):
            key = by_name.get(normalize_name(name))
            if key:
                changes.setdefault(key, [])

        new = draft.model_copy(
            update={
                kind: [
                    item
                    for item in getattr(draft, kind)
                    if normalize_name(item.name) not in by_name
                ]
                for kind in ("characters", "locations", "props")
            }
        )
        cls._normalize_world_ids(new, taken=canon.keys)

        groups: dict[type, list] = {CharacterSpec: [], LocationSpec: [], PropSpec: []}
        for key, updates in changes.items():
            fields = {
                item.field: item.values
                for item in updates
                if item.values and item.field in type(specs[key]).model_fields
            }
            groups[type(specs[key])].append(specs[key].model_copy(update=fields))
        groups[CharacterSpec] += new.characters
        groups[LocationSpec] += new.locations
        # A scene always has someone and somewhere: carry over the latest known.
        for model in (CharacterSpec, LocationSpec):
            if not groups[model]:
                groups[model] += [
                    spec for spec in specs.values() if type(spec) is model
                ][:1]
        return WorldDraft(
            characters=groups[CharacterSpec][:8],
            locations=groups[LocationSpec][:8],
            props=[*groups[PropSpec], *new.props][:12],
            visual_bible=canon.visual_bible,
        )

    async def revise(
        self,
        *,
        current: BaseModel,
        instruction: str,
        preserve: list[str],
        output_model: type[T],
        fallback: Callable[[], T],
    ) -> DirectorDraft[T]:
        return await self._complete_or_fallback(
            system_prompt=(
                "You are revising one approved film-production object. Apply the "
                "requested change fully while retaining all facts the user asked to "
                "preserve and every unrelated field. Return the complete revised "
                "object, never a fragment or commentary. Do not add revision notes "
                "inside creative prose. Preserve stable entity IDs, exact timings, "
                "and schema invariants unless the instruction explicitly requires "
                "a change."
            ),
            user_prompt=compact_json(
                {
                    "current_object": current.model_dump(mode="json"),
                    "requested_change": instruction,
                    "preserve": preserve,
                }
            ),
            output_model=output_model,
            prompt_version=REVISION_PROMPT_VERSION,
            fallback=fallback,
        )

    @staticmethod
    def _normalize_world_ids(
        world: WorldDraft | EpisodeWorldDraft, taken: Iterable[str] = ()
    ) -> None:
        def slug(value: str) -> str:
            cleaned = "".join(
                character.lower() if character.isalnum() else "_"
                for character in value
            )
            return "_".join(part for part in cleaned.split("_") if part)[:80]

        seen = set(taken)
        for prefix, values in (
            ("char", world.characters),
            ("loc", world.locations),
            ("prop", world.props),
        ):
            for index, item in enumerate(values, start=1):
                supplied = item.entity_id.strip().lower()
                supplied_is_valid = (
                    supplied.startswith(f"{prefix}_")
                    and supplied == slug(supplied)
                )
                base = (
                    supplied
                    if supplied_is_valid
                    else f"{prefix}_{slug(item.name) or index}"
                )
                candidate = base
                suffix = 2
                while candidate in seen:
                    candidate = f"{base}_{suffix}"
                    suffix += 1
                item.entity_id = candidate
                seen.add(candidate)

    @staticmethod
    async def _complete_or_fallback(
        *,
        system_prompt: str,
        user_prompt: str,
        output_model: type[T],
        prompt_version: str,
        fallback: Callable[[], T],
    ) -> DirectorDraft[T]:
        if not is_llm_configured():
            return DirectorDraft(
                value=fallback(),
                model="deterministic-local",
                prompt_version=prompt_version,
                fallback=True,
                warning="OPENAI_API_KEY is not configured.",
            )
        try:
            value, usage = await complete_structured(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                output_model=output_model,
                model=settings.reasoning_model,
            )
            return DirectorDraft(
                value=value,
                model=usage.model,
                prompt_version=prompt_version,
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                latency_ms=usage.latency_ms,
            )
        except Exception as error:
            if settings.app_env.lower() in {"production", "staging"}:
                raise
            return DirectorDraft(
                value=fallback(),
                model="deterministic-local",
                prompt_version=prompt_version,
                fallback=True,
                warning=f"Director inference failed: {type(error).__name__}",
            )


cinematic_director = CinematicDirector()
