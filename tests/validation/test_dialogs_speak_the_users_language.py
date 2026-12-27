"""The setup and the settings are read in the user's language.

A sentence that the code puts into a translated text stays English in every language, and so does a
choice that the texts have no name for: it shows the word that is stored.
"""

import json
import re
from pathlib import Path
from string import Formatter

import pytest
from homeassistant.helpers.selector import SelectSelector
from pytest_homeassistant.common import MockConfigEntry

from custom_components import effektguard
from custom_components.effektguard.config_flow import EffektGuardConfigFlow
from custom_components.effektguard.const import CONF_WEATHER_ENTITY, DOMAIN

TEXTS = {
    file.stem: json.loads(file.read_text(encoding="utf-8"))
    for file in (Path(effektguard.__file__).parent / "translations").glob("*.json")
}


@pytest.mark.parametrize(
    ("step", "there"),
    [
        ("nibe", ["number.f750_heat_offset_s1_47011"]),
        ("gespot", ["sensor.gespot_current_price_se3", "sensor.gespot_current_price_se4"]),
    ],
)
async def test_the_setup_fills_only_the_number_found_into_a_text(hass, step, there):
    flow = EffektGuardConfigFlow()
    flow.hass = hass
    for found in ([], there):
        for entity_id in found:
            hass.states.async_set(entity_id, "1")
        given = (await getattr(flow, f"async_step_{step}")())["description_placeholders"]

        for language, texts in TEXTS.items():
            text = texts["config"]["step"][step]["description"]
            filled_in = [given[name] for _, name, _, _ in Formatter().parse(text) if name]
            assert filled_in == [str(len(found))], language


async def test_the_weather_field_says_what_it_is_for(hass):
    """It starts empty, and nothing said what that means."""
    flow = EffektGuardConfigFlow()
    flow.hass = hass
    fields = [str(field) for field in (await flow.async_step_optional())["data_schema"].schema]

    for language, texts in TEXTS.items():
        assert set(texts["config"]["step"]["optional"]["data_description"]) <= set(fields), language
        assert CONF_WEATHER_ENTITY in texts["config"]["step"]["optional"]["data_description"]


async def test_the_settings_name_every_choice(hass):
    """Only a time of day needs no translation."""
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.add_to_hass(hass)
    form = await hass.config_entries.options.async_init(entry.entry_id)

    fields = [
        field
        for part in form["data_schema"].schema.values()
        for field in part.schema.schema.items()
    ]
    for name, select in fields:
        if not isinstance(select, SelectSelector):
            continue
        choices = [
            (choice, choice) if isinstance(choice, str) else (choice["value"], choice["label"])
            for choice in select.config["options"]
        ]
        for language, texts in TEXTS.items():
            named = (
                texts["selector"].get(select.config.get("translation_key"), {}).get("options", {})
            )
            unnamed = [
                label
                for value, label in choices
                if value not in named and not re.fullmatch(r"\d\d:00", label)
            ]
            assert not unnamed, (language, str(name))
