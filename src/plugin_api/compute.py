"""Provisioning rented GPU compute.

A compute-provisioning plugin subclasses `ComputeProvisioner` to teach the
application how to provision, check on, stop, start again and terminate a pod running the
Remote Native worker on one provider (RunPod, ...). Core owns no provider and
owns the `native.remote` backend row a successful `provision()` produces -
see `docs/remote-native.md` and the `runpod-provider` plugin.
"""

from src.features.provisioning.contracts import (
    COMPUTE_STATES,
    STAGE_CREATING,
    STAGE_PREPARING,
    STAGE_READY,
    STAGE_STARTING,
    STAGE_WAITING_WORKER,
    STATE_FAILED,
    STATE_MISSING,
    STATE_PAUSED,
    STATE_PROVISIONING,
    STATE_RUNNING,
    STATE_STARTING,
    STATE_STOPPED,
    STATE_UNKNOWN,
    STATE_UNREACHABLE,
    ComputeCapacityError,
    ComputeFieldBadgeV1,
    ComputeFieldColumnV1,
    ComputeFieldDescriptorV1,
    ComputeFieldGroupV1,
    ComputeFieldOptionV1,
    ComputeProvisioner,
    ComputeProvisionerError,
    ComputeStatus,
    ConnectionTestResult,
    ProgressReporter,
    ProvisionProgress,
    ProvisionRequest,
    ProvisionResult,
)
from src.features.provisioning.hooks import COMPUTE_HOOKS
from src.platform.security.worker_tls import WorkerTls, generate_worker_tls, worker_ssl_context

__all__ = [
    "COMPUTE_STATES",
    "STAGE_CREATING",
    "STAGE_PREPARING",
    "STAGE_READY",
    "STAGE_STARTING",
    "STAGE_WAITING_WORKER",
    "STATE_FAILED",
    "STATE_MISSING",
    "STATE_PAUSED",
    "STATE_PROVISIONING",
    "STATE_RUNNING",
    "STATE_STARTING",
    "STATE_STOPPED",
    "STATE_UNKNOWN",
    "STATE_UNREACHABLE",
    "ComputeCapacityError",
    "ComputeFieldDescriptorV1",
    "ComputeFieldBadgeV1",
    "ComputeFieldColumnV1",
    "ComputeFieldGroupV1",
    "ComputeFieldOptionV1",
    "ComputeProvisioner",
    "ComputeProvisionerError",
    "ComputeStatus",
    "ConnectionTestResult",
    "ProgressReporter",
    "ProvisionProgress",
    "ProvisionRequest",
    "ProvisionResult",
    "COMPUTE_HOOKS",
    "WorkerTls",
    "generate_worker_tls",
    "worker_ssl_context",
]
