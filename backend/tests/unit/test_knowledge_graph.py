import pytest
from app.agents.cinematic_director import (
    CinematicDirector,
    EpisodeWorldDraft,
    ReusedEntity,
    StateChange,
)
from app.core.knowledge_graph import (
    EntityState,
    compact_json,
    compile_canon,
    estimate_tokens,
    observe_cinematic,
    observe_screenplay,
    relevant_passages,
)
from app.domain.production import (
    CharacterSpec,
    CinematicScript,
    LocationSpec,
    PropSpec,
    VisualBible,
)


def script(*names: str, location: str = "The Lighthouse") -> CinematicScript:
    return CinematicScript(
        title="Frosted Glass",
        logline="Mira searches the lighthouse.",
        total_duration_seconds=32,
        beats=[
            {
                "sequence": index,
                "title": f"Beat {index}",
                "story_function": "pressure",
                "action": f"Action {index}",
                "emotional_state": "guarded",
                "duration_seconds": 8,
                "character_names": list(names),
                "location_name": location,
                "prop_names": ["Brass Key"],
            }
            for index in range(1, 5)
        ],
    )


def character(name: str, key: str) -> CharacterSpec:
    return CharacterSpec(
        entity_id=key,
        name=name,
        narrative_role="detective",
        identity_description=f"{name}, forties, grey eyes",
        immutable_traits=["scar on left hand"],
        wardrobe_states=["navy raincoat"],
        performance_notes=["still"],
        prohibited_drift=["no age change"],
        preview_url="/v1/old-project/image",
    )


LIGHTHOUSE = LocationSpec(
    entity_id="loc_lighthouse",
    name="The Lighthouse",
    geography="round tower",
    landmarks=["red door"],
    palette=["white"],
    lighting_states=["dawn"],
    prohibited_drift=["no second tower"],
)
KEY = PropSpec(
    entity_id="prop_key",
    name="Brass Key",
    story_function="opens the tower",
    materials=["brass"],
    continuity_states=["clean"],
)
BIBLE = VisualBible(
    palette=["blue"],
    contrast="low",
    lighting_grammar=["soft"],
    camera_grammar=["slow"],
    texture=["grain"],
    negative_style_rules=["no neon"],
)


def series(extra: int = 0) -> tuple[list[EntityState], dict]:
    """Episode 1 as stored, plus ``extra`` other episodes with their own cast."""
    seen = observe_cinematic(
        script("Mira Kade"), [character("Mira Kade", "char_mira"), LIGHTHOUSE, KEY], BIBLE
    )
    states = [
        EntityState(i.type, i.key, i.name, i.facts, last_episode=1)
        for i in seen.entities
    ]
    links = {pair: [1] for pair in seen.links}
    for episode in range(2, extra + 2):
        other = character(f"Stranger{episode}", f"char_stranger{episode}")
        states.append(
            EntityState(
                "character",
                other.entity_id,
                other.name,
                other.model_dump(exclude={"entity_id", "name"}),
                episode,
            )
        )
        states.append(
            EntityState("episode", f"ep_{episode}", f"E{episode}", {"logline": "x " * 50}, episode)
        )
    return states, links


def test_facts_come_from_approved_objects() -> None:
    seen = observe_cinematic(
        script("Mira Kade"), [character("Mira Kade", "char_mira"), LIGHTHOUSE, KEY], BIBLE
    )
    mira = next(item for item in seen.entities if item.key == "char_mira")
    assert mira.facts["last_seen"]["action"] == "Action 4"
    assert "preview_url" not in mira.facts
    assert ("char_mira", "loc_lighthouse") in seen.links


def test_screenplay_facts_skip_the_narrator() -> None:
    seen = observe_screenplay(
        {
            "title": "Pilot",
            "scenes": [
                {
                    "location": "मुंबई स्टेशन",
                    "narrative_purpose": "They meet",
                    "dialogue": [
                        {"character_name": "राहुल"},
                        {"character_name": "Narrator"},
                    ],
                }
            ],
        }
    )
    assert {item.name for item in seen.entities} == {"मुंबई स्टेशन", "राहुल", "Pilot"}
    assert len({item.key for item in seen.entities}) == 3


@pytest.mark.parametrize("episodes", [10, 300])
def test_canon_stays_in_budget_and_on_topic(episodes: int) -> None:
    states, links = series(episodes)
    canon = compile_canon(states, links, "Mira returns with a new clue.", 400)
    assert canon.tokens <= 400
    assert "grey eyes" in canon.text
    # Linked to Mira, although the new story does not name it.
    assert "loc_lighthouse" in canon.entities
    assert "Stranger5" not in canon.text


def test_tiny_budget_keeps_named_entities_short() -> None:
    states, links = series()
    canon = compile_canon(states, links, "Mira returns.", 100)
    assert canon.tokens <= 100
    assert "char_mira" in canon.entities


def test_world_is_merged_without_redescribing_known_entities() -> None:
    states, links = series()
    new_script = script("Mira Kade", "Jonas Wren")
    canon = compile_canon(states, links, new_script.model_dump_json(), 1200)
    draft = EpisodeWorldDraft(
        reused=[
            ReusedEntity(
                entity_id="prop_key",
                changes=[StateChange(field="continuity_states", values=["bent"])],
            ),
            ReusedEntity(entity_id="char_invented"),
        ],
        characters=[
            character("Jonas Wren", "char_mira"),  # ID already taken.
            character("mira kade", "char_other"),  # Already known.
        ],
    )
    world = CinematicDirector._merge_world(draft, new_script, canon)
    assert [(c.entity_id, c.name) for c in world.characters] == [
        ("char_mira", "Mira Kade"),
        ("char_mira_2", "Jonas Wren"),
    ]
    assert world.locations == [LIGHTHOUSE]
    assert world.props[0].continuity_states == ["bent"]
    assert world.visual_bible == BIBLE


def test_long_story_is_cut_to_relevant_passages() -> None:
    filler = "The harbour was quiet that year. Boats came. Boats went. " * 200
    story = f"{filler}\nMira Kade had silver hair and a scar.\n{filler}"
    passages = relevant_passages(story, ["Mira Kade"], 200)
    assert "silver hair" in passages
    assert estimate_tokens(passages) <= 200
    assert relevant_passages("Short story.", ["Mira"], 200) == "Short story."


def test_compact_json_keeps_non_latin_text() -> None:
    assert compact_json({"a": "नमस्ते"}) == '{"a":"नमस्ते"}'
