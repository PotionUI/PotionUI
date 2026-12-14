<script lang="ts">
	import { onMount, onDestroy, tick, untrack } from 'svelte';
	import { isAxiosError } from 'axios';
	import { Alert, Badge, Button, Spinner } from '$lib/components/ui';
	import Icon from '$lib/components/Icon.svelte';
	import { DetailSection } from '$lib/components/detail';
	import ConfirmModal from '$lib/components/modals/ConfirmModal.svelte';
	import { getApiErrorMessage, logger } from '$lib/utils/logger';
	import { toasts } from '$lib/stores/toast';
	import { adminWebSocket } from '$lib/services/adminWebsocket';
	import {
		getProvisionedComputeByBackend,
		getSettings,
		provisionCompute,
		refreshProvisionedComputeStatus
	} from '$lib/services/admin-api';
	import type { ProvisionedCompute } from '$lib/services/admin-api';
	import {
		statusVariant,
		stageLabel,
		formatClockTime,
		checkedAgo,
		isBringingUp,
		bringUpTitle,
		canStart,
		isNearBottom,
		confirmTitle,
		confirmMessage,
		canClone,
		cloneConfirmMessage,
		CLONE_CONFIRM_TITLE,
		canChangeBid,
		rentalSummary,
		PAUSED_NOTICE,
		isComputeGone,
		acceptsComputeRow
	} from './provisionedComputeView';
	import { startCompute, stopCompute, terminateCompute, cloneCompute, changeBid } from './provisionedComputeActions';
	import { setIdleStop } from './computeIdleActions';
	import { IDLE_STOP_KEY, normalizeIdleStopMinutes } from './settings/idleStop';
	import { accruedNow, isDownloadingPackages, statTiles, stillBillingNotice } from './computeCost';
	import ComputeBringUp from './ComputeBringUp.svelte';
	import ComputeIdleStop from './ComputeIdleStop.svelte';
	import ComputeStatStrip from './ComputeStatStrip.svelte';
	import ChangeBidDialog from './ChangeBidDialog.svelte';
	import ComputeProvisionFormFields from './ComputeProvisionFormFields.svelte';
	import { ComputeProvisionForm } from './computeProvisionForm.svelte';
	import { packageNamesFor } from './modelPackages';
	import { createVisiblePoll } from '$lib/utils/visiblePoll';

	/**
	 * Shown on a backend's detail pane. Three states, discriminated by whether
	 * `GET by-backend/{id}` finds a linked row and (when it doesn't) whether
	 * this is an unconfigured `native.remote` backend:
	 *  - a linked `ProvisionedCompute` row exists → a status card keyed off
	 *    `row.status` (provisioning/starting/running/stopped/missing/unreachable/failed/unknown),
	 *    kept live by the admin WebSocket's `compute_status` broadcasts, with a
	 *    30s poll as a fallback if the socket drops. A stopped row's "Start"
	 *    (`POST /{id}/start`) flips it to `starting` and streams the same
	 *    timeline provisioning does.
	 *  - no row, and the backend is an unconfigured `native.remote` row → the
	 *    provision form (provider select → dynamic descriptor fields → Provision),
	 *    which rents compute through a `ComputeProvisioner` plugin and fills this
	 *    backend in (`POST /api/admin/provisioning`). The same form reopens over
	 *    a `failed` row via `reprovisioning` - the server replaces the row.
	 *  - no row otherwise (hand-connected, or a non-remote driver) → renders
	 *    nothing; the sibling `BackendForm` below already covers connect-by-hand.
	 * The caller re-mounts this with `{#key backendId}` when the selected backend
	 * changes, so `onMount` re-runs cleanly instead of reacting to a changing prop.
	 */
	const NATIVE_REMOTE_DRIVER = 'native.remote';

	let {
		backendId,
		backendDriver,
		configured,
		backendEnabled,
		onStopped,
		onProvisioned,
		onTerminated,
		onCloned = () => {},
		onEnableBackend
	}: {
		backendId: string;
		backendDriver: string;
		configured: boolean;
		backendEnabled: boolean;
		onStopped: () => void;
		onProvisioned: () => void;
		onTerminated: () => void;
		onCloned?: () => void;
		onEnableBackend: () => Promise<void> | void;
	} = $props();

	const POLL_INTERVAL_MS = 30000;
	const CLOCK_TICK_MS = 1000;
	let unsubscribeComputeStatus: (() => void) | null = null;
	let unsubscribeComputeRemoved: (() => void) | null = null;
	const removedRowIds = new Set<string>();

	let loading = $state(true);
	let row = $state<ProvisionedCompute | null>(null);
	let pendingAction = $state<'stop' | 'terminate' | null>(null);
	let acting = $state(false);
	let starting = $state(false);
	let cloneConfirmOpen = $state(false);
	let cloning = $state(false);
	let bidDialogOpen = $state(false);
	let bidBusy = $state(false);
	let now = $state(Date.now());
	let receivedAt = $state(Date.now());
	let globalIdleMinutes = $state(0);
	let idleBusy = $state(false);

	$effect.pre(() => {
		void row;
		receivedAt = untrack(() => Date.now());
	});

	// Timeline scroll cap: only one `timeline` snippet instance is ever mounted
	// at a time (the surrounding branches are mutually exclusive), so a single
	// scroll ref/flag pair covers whichever one is showing.
	const TIMELINE_BOTTOM_THRESHOLD_PX = 24;
	let timelineEl = $state<HTMLDivElement | null>(null);
	let timelineAtBottom = $state(true);
	// Collapsed disclosure over `row.progress` once the row has left a
	// bring-up state - kept collapsed by default so a long-finished card
	// doesn't reopen a wall of history every time it's viewed.
	let bringUpLogExpanded = $state(false);

	function scrollTimelineToBottom() {
		if (!timelineEl) return;
		timelineEl.scrollTop = timelineEl.scrollHeight;
		timelineAtBottom = true;
	}

	function handleTimelineScroll() {
		if (!timelineEl) return;
		timelineAtBottom = isNearBottom(
			timelineEl.scrollTop,
			timelineEl.clientHeight,
			timelineEl.scrollHeight,
			TIMELINE_BOTTOM_THRESHOLD_PX
		);
	}

	/** Pins the freshly-mounted scroll container to its bottom - avoids a
	 * flash of the top entries before the first auto-follow effect run. */
	function pinTimelineOnMount(node: HTMLDivElement) {
		node.scrollTop = node.scrollHeight;
		timelineAtBottom = true;
	}

	$effect(() => {
		void row?.progress.length;
		if (!timelineEl || !timelineAtBottom) return;
		tick().then(() => {
			if (timelineEl && timelineAtBottom) timelineEl.scrollTop = timelineEl.scrollHeight;
		});
	});

	function dropRow(rowId: string) {
		removedRowIds.add(rowId);
		if (row?.id !== rowId) return;
		statusPoll.stop();
		row = null;
		cloneConfirmOpen = false;
		bidDialogOpen = false;
		pendingAction = null;
		if (backendDriver === NATIVE_REMOTE_DRIVER && form.providers.length === 0) void form.loadProviders();
		onTerminated();
	}

	async function pollStatus() {
		if (!row) return;
		const polledId = row.id;
		try {
			const response = await refreshProvisionedComputeStatus(polledId);
			if (isComputeGone(response)) {
				dropRow(polledId);
			} else if (response.success && response.data && acceptsComputeRow(response.data, removedRowIds, row, true)) {
				row = response.data;
			}
		} catch {
			// Transient poll failure - the next tick retries, nothing to surface.
		}
	}

	const statusPoll = createVisiblePoll(pollStatus, POLL_INTERVAL_MS);
	const clockPoll = createVisiblePoll(() => {
		now = Date.now();
	}, CLOCK_TICK_MS);

	onMount(async () => {
		// Subscribed before the initial fetch below awaits, so a `compute_status`
		// broadcast that lands in that gap updates `row` instead of being missed
		// until the next poll.
		unsubscribeComputeStatus = adminWebSocket.onComputeStatus(({ row: incoming }) => {
			if (incoming.backend_id === backendId && acceptsComputeRow(incoming, removedRowIds)) row = incoming;
		});
		unsubscribeComputeRemoved = adminWebSocket.onComputeRemoved(({ rowId }) => dropRow(rowId));
		if (!adminWebSocket.isConnected()) {
			adminWebSocket.connectAsync().catch((err) => {
				logger.error('Admin WebSocket unavailable - infrastructure status will not stream live:', err);
			});
		}

		try {
			const response = await getProvisionedComputeByBackend(backendId);
			// A `compute_status` broadcast may have already set `row` while this
			// awaited - only apply the fetch if nothing newer has landed.
			if (response.success && response.data && !row && acceptsComputeRow(response.data, removedRowIds)) {
				row = response.data;
			}
			if (row) statusPoll.start();
		} catch (e: unknown) {
			if (!isAxiosError(e) || e.response?.status !== 404) {
				toasts.error(getApiErrorMessage(e, 'Failed to load infrastructure status'));
			}
		} finally {
			loading = false;
		}

		void form.loadPackages();
		if (!row && backendDriver === NATIVE_REMOTE_DRIVER && !configured) {
			void form.loadProviders();
		}

		clockPoll.start();
		void loadGlobalIdleMinutes();
	});

	onDestroy(() => {
		statusPoll.stop();
		unsubscribeComputeStatus?.();
		unsubscribeComputeRemoved?.();
		clockPoll.stop();
	});

	async function loadGlobalIdleMinutes() {
		try {
			const response = await getSettings();
			if (response.success && response.data) {
				globalIdleMinutes = normalizeIdleStopMinutes(response.data[IDLE_STOP_KEY]);
			}
		} catch {
			globalIdleMinutes = 0;
		}
	}

	async function changeIdleStop(minutes: number | null) {
		if (!row || idleBusy) return;
		idleBusy = true;
		try {
			const updated = await setIdleStop(row, minutes);
			if (updated) row = updated;
		} finally {
			idleBusy = false;
		}
	}

	function requestStop() {
		pendingAction = 'stop';
	}

	function requestTerminate() {
		pendingAction = 'terminate';
	}

	async function confirmPendingAction() {
		if (!pendingAction || !row) return;
		const kind = pendingAction;
		const target = row;
		acting = true;
		try {
			if (kind === 'stop') {
				const updated = await stopCompute(target);
				if (updated) {
					row = updated;
					onStopped();
				}
			} else if (await terminateCompute(target)) {
				dropRow(target.id);
			}
		} finally {
			acting = false;
			pendingAction = null;
		}
	}

	async function startRow() {
		if (!row || starting) return;
		starting = true;
		try {
			const updated = await startCompute(row);
			if (updated) row = updated;
		} finally {
			starting = false;
		}
	}

	// ---- Provision form: unconfigured native.remote backend, no linked row,
	// or a `failed` row being provisioned again ----

	let reprovisioning = $state(false);
	const form = new ComputeProvisionForm();
	let provisioning = $state(false);
	let provisionError = $state<string | null>(null);

	let rowPackageNames = $derived(packageNamesFor(row?.package_ids, form.packages));
	let tiles = $derived(row ? statTiles(row, receivedAt, now) : []);
	let billingNotice = $derived(row ? stillBillingNotice(row) : null);
	let downloadingModels = $derived(row ? isDownloadingPackages(row) : false);
	let confirmRow = $derived(row ? { ...row, accrued_cost: accruedNow(row, receivedAt, now) } : null);
	let canProvision = $derived(!provisioning && form.canSubmit);

	let showProvisionForm = $derived(
		(!row && backendDriver === NATIVE_REMOTE_DRIVER && !configured) || reprovisioning
	);

	function startReprovision() {
		reprovisioning = true;
		provisionError = null;
		if (form.providers.length === 0) void form.loadProviders();
	}

	async function confirmBid(price: number) {
		if (!row || bidBusy) return;
		bidBusy = true;
		try {
			const updated = await changeBid(row, price);
			if (updated) {
				row = updated;
				bidDialogOpen = false;
			}
		} finally {
			bidBusy = false;
		}
	}

	async function confirmClone() {
		if (!row || cloning) return;
		cloning = true;
		try {
			const created = await cloneCompute(row);
			if (created) onCloned();
		} finally {
			cloning = false;
			cloneConfirmOpen = false;
		}
	}

	async function submitProvision() {
		if (!canProvision) return;
		provisioning = true;
		provisionError = null;
		try {
			const response = await provisionCompute({
				provider_id: form.selectedProviderId,
				backend_id: backendId,
				values: form.submittedValues,
				...(form.submittedPackageIds.length ? { package_ids: form.submittedPackageIds } : {})
			});
			if (response.success && response.data) {
				toasts.info(`Bringing up "${response.data.profile_name}"…`);
				row = response.data;
				reprovisioning = false;
				statusPoll.start();
				onProvisioned();
			} else {
				provisionError = response.message || 'Failed to provision compute';
			}
		} catch (e: unknown) {
			provisionError = getApiErrorMessage(e, 'Failed to provision compute');
		} finally {
			provisioning = false;
		}
	}
</script>

{#snippet timeline(entries: ProvisionedCompute['progress'], live: boolean, lastDotVariant: 'signal' | 'danger' = 'signal')}
	{#if entries.length === 0}
		<div class="flex items-center gap-2 text-sm text-fg-muted">
			<Spinner size="sm" />
			<span>Starting…</span>
		</div>
	{:else}
		<div class="relative">
			<div
				bind:this={timelineEl}
				use:pinTimelineOnMount
				onscroll={handleTimelineScroll}
				class="max-h-64 overflow-y-auto"
			>
				{#each entries as entry, i (i)}
					{@const isLast = i === entries.length - 1}
					<div class="relative flex gap-3 pb-3 last:pb-0">
						<div class="relative flex-shrink-0 w-4 flex justify-center">
							{#if !isLast}
								<span class="absolute top-3 bottom-0 w-px bg-line"></span>
							{/if}
							{#if isLast && live}
								<Spinner size="sm" />
							{:else if isLast && lastDotVariant === 'danger'}
								<span class="mt-1.5 w-1.5 h-1.5 rounded-full bg-danger"></span>
							{:else}
								<span class="mt-1.5 w-1.5 h-1.5 rounded-full bg-signal"></span>
							{/if}
						</div>
						<div class="flex-1 min-w-0 flex items-start justify-between gap-3">
							<div class="min-w-0">
								<p class="text-sm font-medium text-fg">{stageLabel(entry.stage)}</p>
								<p class="text-sm text-fg-muted">{entry.message}</p>
							</div>
							<span class="font-mono tabular-nums text-xs text-fg-subtle flex-shrink-0">{formatClockTime(entry.at)}</span>
						</div>
					</div>
				{/each}
			</div>
			{#if !timelineAtBottom}
				<Button
					variant="secondary"
					size="xs"
					icon="chevron-down"
					class="absolute bottom-1 right-1 shadow-floating"
					onclick={scrollTimelineToBottom}
				>
					Latest
				</Button>
			{/if}
		</div>
	{/if}
{/snippet}

{#snippet bringUpLog(entries: ProvisionedCompute['progress'])}
	{#if entries.length > 0}
		<div class="rounded border border-line">
			<button
				type="button"
				class="flex w-full items-center justify-between px-3 py-2 text-sm text-fg hover:bg-surface-2 transition-colors {bringUpLogExpanded
					? 'rounded-t border-b border-line'
					: 'rounded'}"
				onclick={() => (bringUpLogExpanded = !bringUpLogExpanded)}
				aria-expanded={bringUpLogExpanded}
			>
				<span class="font-medium">Bring-up log</span>
				<span class="flex items-center gap-2">
					<span class="font-mono tabular-nums text-xs text-fg-subtle">{entries.length}</span>
					<Icon
						name="chevron-down"
						className="w-3.5 h-3.5 text-fg-subtle transition-transform {bringUpLogExpanded ? 'rotate-180' : ''}"
					/>
				</span>
			</button>
			{#if bringUpLogExpanded}
				<div class="px-3 py-2">
					{@render timeline(entries, false)}
				</div>
			{/if}
		</div>
	{/if}
{/snippet}

{#if loading}
	<DetailSection label="Infrastructure">
		<div class="flex items-center justify-center py-6"><Spinner size="md" /></div>
	</DetailSection>
{:else if row && !showProvisionForm}
	<DetailSection label="Infrastructure">
		{#snippet headerExtra()}
			<Badge variant={statusVariant(row!.status)} size="sm" dot class="uppercase">{row!.status}</Badge>
		{/snippet}
		<div class="space-y-4">
			{#if isBringingUp(row.status)}
				<ComputeBringUp {row} title={row.status === 'starting' ? 'Starting your GPU' : 'Bringing up your GPU'} />
				{@render bringUpLog(row.progress)}
			{:else if row.status === 'failed'}
				<Alert variant="danger" density="compact" title="Provisioning failed">
					{row.status_detail}
					{#if billingNotice}<span class="block">{billingNotice.text}</span>{/if}
				</Alert>
				<ComputeBringUp {row} title="Provisioning failed" />
				{@render bringUpLog(row.progress)}
			{:else}
				{#if billingNotice}
					<Alert variant={billingNotice.tone} density="compact">{billingNotice.text}</Alert>
				{/if}
				{#if downloadingModels}
					<ComputeBringUp
						{row}
						title="Downloading models"
						subtitle="The GPU is up. Your model packages are copying onto it."
					/>
				{/if}
				<ComputeStatStrip {tiles} />
				<dl class="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1.5 text-sm">
					<dt class="text-fg-subtle">Pod ID</dt>
					<dd class="font-mono tabular-nums text-fg-muted truncate min-w-0">{row.resource_ref ?? row.handle}</dd>

					<dt class="text-fg-subtle">Provider</dt>
					<dd class="font-mono text-fg-muted truncate min-w-0">{row.provider_id}</dd>

					{#if row.region}
						<dt class="text-fg-subtle">Location</dt>
						<dd class="font-mono text-fg-muted truncate min-w-0">{row.region}</dd>
					{/if}

					{#if rentalSummary(row)}
						<dt class="text-fg-subtle">Rental</dt>
						<dd class="font-mono tabular-nums text-fg-muted truncate min-w-0">{rentalSummary(row)}</dd>
					{/if}

					{#if rowPackageNames.length}
						<dt class="text-fg-subtle">Packages</dt>
						<dd class="text-fg-muted truncate min-w-0">{rowPackageNames.join(', ')}</dd>
					{/if}
				</dl>
				{#if row.status === 'running'}
					<ComputeIdleStop {row} globalMinutes={globalIdleMinutes} {now} busy={idleBusy} onChange={changeIdleStop} />
				{/if}
				{#if row.status !== 'running' && row.status !== 'paused' && row.status_detail}
					<p class="text-sm text-fg-muted">{row.status_detail}</p>
				{/if}
				{#if checkedAgo(row.status_checked_at, now)}
					<p class="font-mono tabular-nums text-xs text-fg-subtle">{checkedAgo(row.status_checked_at, now)}</p>
				{/if}

				{#if row.status === 'running' && !backendEnabled}
					<Alert variant="info" density="compact">
						Worker is back. The backend was disabled while it was stopped.
						{#snippet actions()}
							<Button variant="secondary" size="sm" onclick={onEnableBackend}>Enable backend</Button>
						{/snippet}
					</Alert>
				{/if}

				{@render bringUpLog(row.progress)}
			{/if}
		</div>
		{#snippet footer()}
			{#if isBringingUp(row!.status)}
				<Button variant="danger" size="sm" icon="trash" disabled={acting} onclick={requestTerminate}>
					Terminate
				</Button>
			{:else if row!.status === 'failed'}
				<Button variant="secondary" size="sm" onclick={startReprovision}>Provision again</Button>
				<Button variant="danger" size="sm" icon="trash" disabled={acting} onclick={requestTerminate}>
					Terminate
				</Button>
			{:else}
				{#if canStart(row!.status)}
					<Button
						variant="secondary"
						size="sm"
						icon="play"
						loading={starting}
						disabled={acting || starting}
						onclick={startRow}
					>
						Start
					</Button>
				{:else}
					<Button
						variant="secondary"
						size="sm"
						icon="pause"
						disabled={acting || row!.status !== 'running'}
						onclick={requestStop}
					>
						Stop
					</Button>
				{/if}
				{#if row!.status === 'unreachable' || row!.status === 'unknown'}
					<Button variant="secondary" size="sm" icon="refresh" disabled={acting || starting} onclick={pollStatus}>
						Check again
					</Button>
				{/if}
				{#if canChangeBid(row!)}
					<Button
						variant="secondary"
						size="sm"
						icon="edit"
						disabled={acting || starting || bidBusy}
						onclick={() => (bidDialogOpen = true)}
					>
						Change bid
					</Button>
				{/if}
				{#if canClone(row!)}
					<Button
						variant="secondary"
						size="sm"
						icon="copy"
						disabled={acting || starting || cloning}
						onclick={() => (cloneConfirmOpen = true)}
					>
						Rent another
					</Button>
				{/if}
				<Button variant="danger" size="sm" icon="trash" disabled={acting || starting} onclick={requestTerminate}>
					Terminate
				</Button>
			{/if}
		{/snippet}
	</DetailSection>

	<ConfirmModal
		isOpen={pendingAction !== null}
		title={confirmTitle(pendingAction ?? 'stop')}
		message={confirmMessage(pendingAction ?? 'stop', confirmRow ?? row)}
		variant={pendingAction === 'terminate' ? 'danger' : 'warning'}
		busy={acting}
		on:confirm={confirmPendingAction}
		on:cancel={() => (pendingAction = null)}
	/>

	{#if bidDialogOpen}
		<ChangeBidDialog {row} busy={bidBusy} onConfirm={confirmBid} onCancel={() => (bidDialogOpen = false)} />
	{/if}

	<ConfirmModal
		isOpen={cloneConfirmOpen}
		title={CLONE_CONFIRM_TITLE}
		message={cloneConfirmMessage(row)}
		confirmLabel="Rent another"
		variant="warning"
		busy={cloning}
		on:confirm={confirmClone}
		on:cancel={() => (cloneConfirmOpen = false)}
	/>
{:else if showProvisionForm}
	<DetailSection label="Infrastructure">
		<div class="space-y-4">
			{#if row?.status === 'failed'}
				<Alert variant="danger" density="compact" title="Previous attempt failed">
					{row.status_detail}
				</Alert>
			{/if}

			<ComputeProvisionFormFields
				{form}
				submitError={provisionError}
				emptyMessage="No compute providers are available — enable a provider plugin (Admin → Plugins) to provision a worker here, or connect one by hand below."
			/>
		</div>
		{#snippet footer()}
			{#if !form.providersLoading && form.providers.length > 0}
				<Button variant="primary" size="sm" loading={provisioning} disabled={!canProvision} onclick={submitProvision}>
					{provisioning ? 'Provisioning…' : 'Provision'}
				</Button>
			{/if}
		{/snippet}
	</DetailSection>
{/if}
