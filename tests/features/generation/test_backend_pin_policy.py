from types import SimpleNamespace

import pytest

from src.features.generation.backend_pin import (
    PIN_ALLOWED_IDS_SETTING,
    PIN_USERS_SETTING,
    BackendPinPolicy,
)
from src.features.generation.exceptions import BackendPinError


def _config(backend_id, name, engine="native", enabled=True):
    return SimpleNamespace(
        id=backend_id, name=name, engine=engine, enabled=enabled, host="10.0.0.9", url="http://10.0.0.9:8188"
    )


class _Settings:
    def __init__(self, users=False, allowed=None):
        self.values = {PIN_USERS_SETTING: users, PIN_ALLOWED_IDS_SETTING: allowed if allowed is not None else []}

    def get_setting(self, key, default=None, user_id=None):
        return self.values.get(key, default)


def _policy(configs, users=False, allowed=None):
    registry = SimpleNamespace(backend_config_store=SimpleNamespace(get_backends=lambda: list(configs)))
    return BackendPinPolicy(_Settings(users, allowed), registry)


CONFIGS = [
    _config("b1", "Main GPU"),
    _config("b2", "Spare GPU"),
    _config("b3", "Retired", enabled=False),
    _config("b4", "Comfy Box", engine="comfyui"),
]


class TestAbsentField:
    @pytest.mark.parametrize("ref", [None, "", "   "])
    def test_a_blank_reference_is_a_no_op_even_for_a_user_who_may_not_pin(self, ref):
        assert _policy(CONFIGS).resolve(ref, "native", "p", False) is None

    def test_a_blank_reference_never_reads_the_settings(self):
        class Boom:
            def get_setting(self, *args, **kwargs):
                raise AssertionError("settings read")

        registry = SimpleNamespace(backend_config_store=SimpleNamespace(get_backends=lambda: []))

        assert BackendPinPolicy(Boom(), registry).resolve(None, "native", "p", False) is None


class TestPermission:
    def test_a_regular_user_is_refused_by_default(self):
        with pytest.raises(BackendPinError) as raised:
            _policy(CONFIGS).resolve("b1", "native", "p", False)

        assert raised.value.code == "backend_pin_forbidden"
        assert raised.value.status_code == 403

    def test_a_regular_user_may_pin_once_the_switch_is_on_and_the_list_is_empty(self):
        policy = _policy(CONFIGS, users=True)

        assert policy.resolve("b1", "native", "p", False) == "b1"
        assert policy.resolve("b2", "native", "p", False) == "b2"

    def test_the_allow_list_narrows_what_a_regular_user_can_reach(self):
        policy = _policy(CONFIGS, users=True, allowed=["b2"])

        assert policy.resolve("Spare GPU", "native", "p", False) == "b2"
        with pytest.raises(BackendPinError) as raised:
            policy.resolve("b1", "native", "p", False)
        assert raised.value.code == "backend_not_found"
        assert raised.value.status_code == 404

    def test_a_regular_user_cannot_see_a_disabled_backend(self):
        with pytest.raises(BackendPinError) as raised:
            _policy(CONFIGS, users=True).resolve("b3", "native", "p", False)

        assert raised.value.code == "backend_not_found"

    def test_an_admin_may_pin_with_the_switch_off(self):
        assert _policy(CONFIGS).resolve("b1", "native", "p", True) == "b1"

    def test_an_admin_is_not_limited_by_the_allow_list(self):
        assert _policy(CONFIGS, users=True, allowed=["b2"]).resolve("b1", "native", "p", True) == "b1"

    def test_an_admin_key_without_the_admin_scope_is_a_regular_user(self):
        with pytest.raises(BackendPinError) as raised:
            _policy(CONFIGS).resolve("b1", "native", "p", False)

        assert raised.value.code == "backend_pin_forbidden"

    def test_malformed_allow_list_values_are_ignored(self):
        policy = _policy(CONFIGS, users=True)
        policy._settings.values[PIN_ALLOWED_IDS_SETTING] = "not-a-list"

        assert policy.resolve("b1", "native", "p", False) == "b1"


class TestMatching:
    def test_an_id_matches_exactly(self):
        assert _policy(CONFIGS).resolve("b2", "native", "p", True) == "b2"

    def test_a_display_name_matches_ignoring_case(self):
        assert _policy(CONFIGS).resolve("main gpu", "native", "p", True) == "b1"

    def test_surrounding_whitespace_is_ignored(self):
        assert _policy(CONFIGS).resolve("  b1  ", "native", "p", True) == "b1"

    def test_an_id_wins_over_a_name_that_equals_it(self):
        configs = [_config("alpha", "Other"), _config("x", "alpha")]

        assert _policy(configs).resolve("alpha", "native", "p", True) == "alpha"

    def test_two_backends_with_the_same_name_are_ambiguous(self):
        configs = [_config("b1", "Twin"), _config("b2", "twin")]

        with pytest.raises(BackendPinError) as raised:
            _policy(configs).resolve("TWIN", "native", "p", True)

        assert raised.value.code == "backend_pin_ambiguous"
        assert raised.value.status_code == 422
        assert "Use the backend id" in str(raised.value)

    def test_ambiguity_among_hidden_backends_is_not_revealed_to_a_user(self):
        configs = [_config("b1", "Twin"), _config("b2", "Twin")]
        policy = _policy(configs, users=True, allowed=["b1"])

        assert policy.resolve("Twin", "native", "p", False) == "b1"

    def test_an_unknown_reference_is_not_found(self):
        with pytest.raises(BackendPinError) as raised:
            _policy(CONFIGS).resolve("nope", "native", "p", True)

        assert raised.value.code == "backend_not_found"
        assert raised.value.status_code == 404

    def test_a_not_found_message_for_a_user_lists_what_they_may_pick(self):
        with pytest.raises(BackendPinError) as raised:
            _policy(CONFIGS, users=True, allowed=["b1", "b2"]).resolve("nope", "native", "p", False)

        assert "Main GPU, Spare GPU" in str(raised.value)

    def test_a_not_found_message_for_a_user_never_names_disabled_or_unlisted_backends_or_hosts(self):
        with pytest.raises(BackendPinError) as raised:
            _policy(CONFIGS, users=True, allowed=["b1"]).resolve("Retired", "native", "p", False)

        message = str(raised.value)
        assert raised.value.code == "backend_not_found"
        assert "Main GPU" in message
        assert not any(hidden in message for hidden in ("Retired", "Spare GPU", "Comfy Box", "10.0.0.9", "http://"))

    def test_a_disabled_backend_is_reported_to_a_user_exactly_like_an_unknown_one(self):
        policy = _policy(CONFIGS, users=True)
        with pytest.raises(BackendPinError) as disabled:
            policy.resolve("Retired", "native", "p", False)
        with pytest.raises(BackendPinError) as unknown:
            policy.resolve("Nothing Here", "native", "p", False)

        assert (disabled.value.code, disabled.value.status_code) == (unknown.value.code, unknown.value.status_code)

    def test_a_grant_revoked_after_the_first_resolution_fails_the_next_one_loudly(self):
        policy = _policy(CONFIGS, users=True)
        assert policy.resolve("b1", "native", "p", False) == "b1"

        policy._settings.values[PIN_USERS_SETTING] = False
        with pytest.raises(BackendPinError) as revoked:
            policy.resolve("b1", "native", "p", False)
        assert revoked.value.code == "backend_pin_forbidden"

        policy._settings.values[PIN_USERS_SETTING] = True
        policy._settings.values[PIN_ALLOWED_IDS_SETTING] = ["b2"]
        with pytest.raises(BackendPinError) as narrowed:
            policy.resolve("b1", "native", "p", False)
        assert narrowed.value.code == "backend_not_found"


class TestUsability:
    def test_an_admin_pinning_a_disabled_backend_is_a_conflict(self):
        with pytest.raises(BackendPinError) as raised:
            _policy(CONFIGS).resolve("b3", "native", "p", True)

        assert raised.value.code == "backend_pin_unusable"
        assert raised.value.status_code == 409
        assert "disabled" in str(raised.value)

    def test_a_backend_of_another_engine_is_a_conflict_naming_both_engines(self):
        with pytest.raises(BackendPinError) as raised:
            _policy(CONFIGS).resolve("b4", "native", "preset-x", True)

        assert raised.value.code == "backend_pin_unusable"
        message = str(raised.value)
        assert "comfyui" in message and "native" in message and "preset-x" in message


class TestPickable:
    def test_an_admin_gets_every_enabled_backend(self):
        choices = _policy(CONFIGS).pickable(True)

        assert choices.allowed is True
        assert [b["id"] for b in choices.backends] == ["b1", "b2", "b4"]

    def test_a_regular_user_gets_nothing_while_the_switch_is_off(self):
        choices = _policy(CONFIGS).pickable(False)

        assert choices.allowed is False
        assert choices.backends == []

    def test_a_regular_user_gets_every_enabled_backend_when_on_with_an_empty_list(self):
        choices = _policy(CONFIGS, users=True).pickable(False)

        assert choices.allowed is True
        assert [b["id"] for b in choices.backends] == ["b1", "b2", "b4"]

    def test_a_regular_user_gets_only_the_allow_listed_enabled_backends(self):
        choices = _policy(CONFIGS, users=True, allowed=["b2", "b3"]).pickable(False)

        assert [b["id"] for b in choices.backends] == ["b2"]

    def test_the_listing_carries_id_name_and_engine_and_never_a_host_or_url(self):
        payload = _policy(CONFIGS).pickable(True).to_dict()

        assert set(payload) == {"allowed", "backends"}
        assert all(set(entry) == {"id", "name", "engine"} for entry in payload["backends"])
        assert "10.0.0.9" not in str(payload)
