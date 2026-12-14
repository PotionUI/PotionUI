from typing import Dict, List, Optional

from src.platform.observability.logger import logger
from src.features.provisioning.contracts import ComputeProvisioner
from src.features.provisioning.hooks import COMPUTE_HOOKS


class ComputeProvisionerRegistry:
    def __init__(self, plugin_registry=None):
        self._plugin_registry = plugin_registry
        self._provisioners: Dict[str, ComputeProvisioner] = {}
        self._load_plugin_provisioners()

    def _load_plugin_provisioners(self) -> None:
        if not self._plugin_registry:
            logger.debug("[COMPUTE_PROVISIONER_REGISTRY] No plugin registry available, skipping discovery")
            return

        try:
            context, success = self._plugin_registry.execute_hook(
                COMPUTE_HOOKS.register, initial_data={"provisioners": {}}
            )
        except Exception as e:
            logger.error(f"[COMPUTE_PROVISIONER_REGISTRY] Failed to run compute.register hook: {e}")
            return

        if not success:
            logger.warning("[COMPUTE_PROVISIONER_REGISTRY] Some compute.register handlers failed")

        registered = context.data.get("provisioners", {}) if context else {}
        current: Dict[str, ComputeProvisioner] = {}
        for provider_id, provisioner_class in registered.items():
            if not (isinstance(provisioner_class, type) and issubclass(provisioner_class, ComputeProvisioner)):
                logger.error(
                    f"[COMPUTE_PROVISIONER_REGISTRY] Provider '{provider_id}' does not subclass ComputeProvisioner"
                )
                continue
            existing = self._provisioners.get(provider_id)
            if existing is not None and type(existing) is provisioner_class:
                current[provider_id] = existing
                continue
            try:
                current[provider_id] = provisioner_class()
                logger.info(f"[COMPUTE_PROVISIONER_REGISTRY] Registered compute provisioner: {provider_id}")
            except Exception as e:
                logger.error(f"[COMPUTE_PROVISIONER_REGISTRY] Failed to instantiate provisioner '{provider_id}': {e}")
        self._provisioners = current

    def get(self, provider_id: str) -> Optional[ComputeProvisioner]:
        self._load_plugin_provisioners()
        return self._provisioners.get(provider_id)

    def list_provisioners(self) -> List[ComputeProvisioner]:
        self._load_plugin_provisioners()
        return list(self._provisioners.values())
