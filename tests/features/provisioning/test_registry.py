from types import SimpleNamespace

from src.features.provisioning.registry import ComputeProvisionerRegistry
from tests.features.provisioning.test_operations import FakeProvisioner


def _provisioner_class(provider_id):
    return type(
        f"{provider_id.title()}Provisioner",
        (FakeProvisioner,),
        {"provider_id": provider_id, "label": provider_id},
    )


class _FakePluginRegistry:
    def __init__(self, registered):
        self.registered = registered

    def execute_hook(self, hook_name, initial_data=None):
        return SimpleNamespace(data={"provisioners": dict(self.registered)}), True


def test_plugin_enabled_after_construction_appears():
    alpha, beta = _provisioner_class("alpha"), _provisioner_class("beta")
    plugins = _FakePluginRegistry({"alpha": alpha})
    registry = ComputeProvisionerRegistry(plugin_registry=plugins)
    assert registry.get("beta") is None

    plugins.registered["beta"] = beta

    assert isinstance(registry.get("beta"), beta)
    assert {p.provider_id for p in registry.list_provisioners()} == {"alpha", "beta"}


def test_plugin_disabled_after_construction_disappears():
    alpha, beta = _provisioner_class("alpha"), _provisioner_class("beta")
    plugins = _FakePluginRegistry({"alpha": alpha, "beta": beta})
    registry = ComputeProvisionerRegistry(plugin_registry=plugins)
    assert registry.get("beta") is not None

    del plugins.registered["beta"]

    assert registry.get("beta") is None
    assert [p.provider_id for p in registry.list_provisioners()] == ["alpha"]


def test_surviving_provisioner_keeps_its_instance():
    alpha, beta = _provisioner_class("alpha"), _provisioner_class("beta")
    plugins = _FakePluginRegistry({"alpha": alpha})
    registry = ComputeProvisionerRegistry(plugin_registry=plugins)
    first = registry.get("alpha")

    plugins.registered["beta"] = beta

    assert registry.get("alpha") is first
    assert registry.list_provisioners()[0] is first


def test_hook_failure_keeps_the_last_known_provisioners():
    alpha = _provisioner_class("alpha")
    plugins = _FakePluginRegistry({"alpha": alpha})
    registry = ComputeProvisionerRegistry(plugin_registry=plugins)
    first = registry.get("alpha")

    def boom(hook_name, initial_data=None):
        raise RuntimeError("hook chain down")

    plugins.execute_hook = boom

    assert registry.get("alpha") is first
