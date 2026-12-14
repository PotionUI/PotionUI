import uuid
from typing import Any, Dict

from src.features.backends.backend_config import BaseBackendConfig
from src.features.backends.backend_registry import BackendRegistry
from src.features.backends.hooks import BACKEND_HOOKS
from src.platform.plugins.runtime_registries import get_global_plugin_registry


async def create_backend(backend_registry: BackendRegistry, backend_data: Dict[str, Any]) -> BaseBackendConfig:
    if 'id' not in backend_data or not backend_data['id']:
        backend_data['id'] = str(uuid.uuid4())

    plugin_registry = get_global_plugin_registry()
    if plugin_registry and plugin_registry.hook_chain:
        context, _ = plugin_registry.hook_chain.execute(
            BACKEND_HOOKS.before_create,
            initial_data={"backend_data": backend_data}
        )
        backend_data = context.get("backend_data", backend_data)

    backend_config_store = backend_registry.backend_config_store
    backend_config = backend_config_store.validate_backend_config(backend_data)

    if backend_config.enabled and not backend_config.is_configured():
        backend_config.enabled = False

    backend_config_store.add_backend(backend_config)

    await backend_registry.refresh_backends()

    if plugin_registry and plugin_registry.hook_chain:
        plugin_registry.hook_chain.execute(
            BACKEND_HOOKS.after_create,
            initial_data={"backend_config": backend_config.model_dump()}
        )

    return backend_config


async def delete_backend(backend_registry: BackendRegistry, backend_id: str) -> None:
    plugin_registry = get_global_plugin_registry()
    if plugin_registry and plugin_registry.hook_chain:
        plugin_registry.hook_chain.execute(
            BACKEND_HOOKS.before_delete,
            initial_data={"backend_id": backend_id}
        )

    backend_registry.backend_config_store.remove_backend(backend_id)

    await backend_registry.refresh_backends()

    if plugin_registry and plugin_registry.hook_chain:
        plugin_registry.hook_chain.execute(
            BACKEND_HOOKS.after_delete,
            initial_data={"backend_id": backend_id}
        )
