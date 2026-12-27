"""A removal deletes what a setup has stored, and a new setup reads nothing of another one.

Every setup used the same two files, and a removal left them. An F1155 set up after an F750 was
removed started with that one's peaks, and with where that one starts its immersion heater: it was
controlled by it. A setup from then keeps those files: nothing is moved at the update.
"""

import asyncio
from datetime import datetime, timezone
from unittest.mock import AsyncMock, patch

import pytest
from homeassistant.config_entries import SOURCE_USER, ConfigEntryDisabler
from homeassistant.helpers.storage import Store
from homeassistant.helpers.update_coordinator import UpdateFailed
from homeassistant.util import dt as dt_util
from pytest_homeassistant.common import MockConfigEntry, async_mock_service

import custom_components.effektguard as effektguard
from custom_components.effektguard.const import (
    CONF_HEAT_PUMP_MODEL,
    CONF_INDOOR_TEMP_METHOD,
    CONF_NIBE_ENTITY,
    CONFIG_ENTRY_MINOR_VERSION,
    DOMAIN,
    INDOOR_TEMP_METHOD_MEDIAN,
    SERVICE_FORCE_OFFSET,
    STORAGE_KEY,
    STORAGE_KEY_LEARNING,
)
from custom_components.effektguard.coordinator import EffektGuardCoordinator

OFFSET = "number.f750_heat_offset_s1_47011"
CELSIUS = {"unit_of_measurement": "°C", "device_class": "temperature"}
NIBE = {
    OFFSET: ("0", {"min": -10, "max": 10, "step": 1}),
    "sensor.f750_outdoor_temp_bt1_40004": ("-2.0", CELSIUS),
    "sensor.f750_supply_temp_bt25_40071": ("35.0", CELSIUS),
    "sensor.f750_degree_minutes_40940": ("-150", {}),
}
F750, F1155 = "nibe_f750", "nibe_f1155"
V1_0_2 = 2  # Its entries' minor version
SHARED = (STORAGE_KEY, STORAGE_KEY_LEARNING)
F750_LEARNED, F1155_LEARNED = (9.7, -1450.0), (8.6, -1200.0)  # Peak in kW, immersion start in DM


@pytest.fixture(autouse=True)
def mid_month(freezer):
    """The peaks are the month's: no test may run over the end of one."""
    freezer.move_to(datetime(2026, 1, 15, 10, 0, 10, tzinfo=timezone.utc))


def _entry(hass, model, minor_version=CONFIG_ENTRY_MINOR_VERSION, disabled_by=None, **data):
    for entity_id, (state, attributes) in NIBE.items():
        hass.states.async_set(entity_id, state, attributes)
    entry = MockConfigEntry(
        domain=DOMAIN,
        minor_version=minor_version,
        disabled_by=disabled_by,
        data={CONF_NIBE_ENTITY: OFFSET, CONF_HEAT_PUMP_MODEL: model, **data},
    )
    entry.add_to_hass(hass)
    return entry


async def _set_up(hass, model, **kwargs):
    entry = _entry(hass, model, **kwargs)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    return entry


async def _learn(coordinator, learned):
    peak, immersion_start = learned
    await coordinator.effect.record_period_measurement(peak, 40, dt_util.now())
    coordinator.engine.immersion_start.restore(
        {"starts": [[dt_util.utcnow().isoformat(), immersion_start]]}
    )


def _knows(hass, entry):
    coordinator = hass.data[DOMAIN][entry.entry_id]
    return coordinator.peak_this_month, coordinator.engine.immersion_start_in_force()


def _nothing(hass, entry):
    return 0.0, hass.data[DOMAIN][entry.entry_id].heat_pump_model.immersion_start_dm


def _files(hass_storage):
    return {key for key in hass_storage if key.startswith(SHARED)}


async def test_a_new_setup_has_nothing_of_the_removed_one(hass, hass_storage):
    entry = await _set_up(hass, F750)
    await _learn(hass.data[DOMAIN][entry.entry_id], F750_LEARNED)
    await hass.config_entries.async_remove(entry.entry_id)
    assert not _files(hass_storage)

    entry = await _set_up(hass, F1155)

    assert _knows(hass, entry) == _nothing(hass, entry)
    await hass.config_entries.async_unload(entry.entry_id)


@pytest.mark.parametrize("removed_was_made_by", [V1_0_2, CONFIG_ENTRY_MINOR_VERSION])
async def test_a_cycle_that_outlives_the_removal_does_not_touch_the_new_setup(
    hass, hass_storage, removed_was_made_by
):
    """It saves as it ends, at any time: here while the new setup is turned off."""
    entry = await _set_up(hass, F750, minor_version=removed_was_made_by)
    removed = hass.data[DOMAIN][entry.entry_id]
    await _learn(removed, F750_LEARNED)
    await hass.config_entries.async_remove(entry.entry_id)
    entry = await _set_up(hass, F1155)
    await _learn(hass.data[DOMAIN][entry.entry_id], F1155_LEARNED)

    await hass.config_entries.async_set_disabled_by(entry.entry_id, ConfigEntryDisabler.USER)
    await removed.effect.async_save()
    await removed._save_learned_data()
    await hass.config_entries.async_set_disabled_by(entry.entry_id, None)

    assert _knows(hass, entry) == F1155_LEARNED
    await hass.config_entries.async_unload(entry.entry_id)


@pytest.mark.parametrize("made_by", [1, V1_0_2])
async def test_an_update_moves_nothing(hass, hass_storage, made_by):
    """The files are the ones v1.0.2 reads, before and after."""
    entry = await _set_up(hass, F750, minor_version=made_by)
    await _learn(hass.data[DOMAIN][entry.entry_id], F750_LEARNED)
    await hass.config_entries.async_reload(entry.entry_id)

    assert _knows(hass, entry) == F750_LEARNED
    assert (_files(hass_storage), entry.minor_version) == (set(SHARED), V1_0_2)
    await hass.config_entries.async_remove(entry.entry_id)
    assert not _files(hass_storage)


async def test_a_new_setup_reads_nothing_that_an_older_version_left(hass, hass_storage):
    old = await _set_up(hass, F750, minor_version=V1_0_2)
    await _learn(hass.data[DOMAIN][old.entry_id], F750_LEARNED)
    await hass.config_entries.async_unload(old.entry_id)
    left = {key: hass_storage[key] for key in SHARED}
    await hass.config_entries.async_remove(old.entry_id)
    hass_storage.update(left)

    flows, answers = hass.config_entries.flow, {CONF_HEAT_PUMP_MODEL: F1155}
    step = await flows.async_init(DOMAIN, context={"source": SOURCE_USER})
    while step["type"] == "form":
        given = {key: answers[key] for key in step["data_schema"].schema if key in answers}
        step = await flows.async_configure(step["flow_id"], given)
        answers = {CONF_NIBE_ENTITY: OFFSET}
    await hass.async_block_till_done()

    entry = step["result"]
    assert _knows(hass, entry) == _nothing(hass, entry)
    await hass.config_entries.async_remove(entry.entry_id)
    assert not _files(hass_storage)


@pytest.mark.parametrize("made_by", [1, V1_0_2])
async def test_the_old_files_stay_while_another_setup_uses_them(hass, hass_storage, made_by):
    """Also one that is turned off."""
    entry = await _set_up(hass, F750, minor_version=V1_0_2)
    await _learn(hass.data[DOMAIN][entry.entry_id], F750_LEARNED)
    other = _entry(hass, F750, minor_version=made_by, disabled_by=ConfigEntryDisabler.USER)

    await hass.config_entries.async_remove(entry.entry_id)
    await hass.config_entries.async_set_disabled_by(other.entry_id, None)

    assert _knows(hass, other) == F750_LEARNED
    await hass.config_entries.async_remove(other.entry_id)
    assert not _files(hass_storage)


async def test_a_file_that_cannot_be_deleted_does_not_keep_the_other(hass, hass_storage):
    entry = await _set_up(hass, F750)
    remove, stuck = Store.async_remove, f"{STORAGE_KEY}.{entry.entry_id}"

    async def all_but_one(store):
        if store.key == stuck:
            raise PermissionError(store.key)
        await remove(store)

    with patch.object(Store, "async_remove", all_but_one):
        await hass.config_entries.async_remove(entry.entry_id)

    assert _files(hass_storage) == {stuck}


async def test_an_update_keeps_a_median_that_was_chosen(hass):
    """Only an entry from before 1.2 has it by default."""
    chosen = {CONF_INDOOR_TEMP_METHOD: INDOOR_TEMP_METHOD_MEDIAN}
    entry = await _set_up(hass, F750, minor_version=V1_0_2, **chosen)

    assert entry.data[CONF_INDOOR_TEMP_METHOD] == INDOOR_TEMP_METHOD_MEDIAN
    await hass.config_entries.async_unload(entry.entry_id)


async def test_an_action_goes_to_the_new_setup_not_to_a_removed_one_that_failed(hass):
    """Home Assistant does not unload one that never started."""
    failed = _entry(hass, F750)
    failure = UpdateFailed("no answer")
    with patch.object(EffektGuardCoordinator, "_async_update_data", side_effect=failure):
        assert not await hass.config_entries.async_setup(failed.entry_id)
    await hass.config_entries.async_remove(failed.entry_id)
    entry = await _set_up(hass, F1155)
    writes = async_mock_service(hass, "number", "set_value")

    with patch.dict(effektguard._service_last_called, clear=True):
        await hass.services.async_call(
            DOMAIN, SERVICE_FORCE_OFFSET, {"offset": -2, "duration": 60}, blocking=True
        )

    assert [write.data["value"] for write in writes] == [-2]
    await hass.config_entries.async_unload(entry.entry_id)


@pytest.mark.parametrize("interrupted", [False, True], ids=["refused", "interrupted"])
async def test_a_setup_that_was_not_unloaded_is_not_forgotten(hass, interrupted):
    """It still controls the pump, until the next restart, and it must take the actions meanwhile."""
    entry = await _set_up(hass, F750)
    coordinator = hass.data[DOMAIN][entry.entry_id]
    if interrupted:
        waits = asyncio.Event()

        async def never_ends(_):
            waits.set()
            await asyncio.Event().wait()

        with patch.object(EffektGuardCoordinator, "async_hand_the_pump_back", never_ends):
            unload = asyncio.create_task(hass.config_entries.async_unload(entry.entry_id))
            await waits.wait()
            unload.cancel()
            await asyncio.wait([unload])
        await hass.config_entries.async_remove(entry.entry_id)
    else:
        refuses = AsyncMock(return_value=False)
        with patch.object(hass.config_entries, "async_unload_platforms", refuses):
            await hass.config_entries.async_remove(entry.entry_id)

    assert hass.data[DOMAIN][entry.entry_id] is coordinator
    await coordinator.async_shutdown()
