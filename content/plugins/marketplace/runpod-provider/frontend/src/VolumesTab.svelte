<script>
	import { onMount } from 'svelte';
	import HostUi from '../../../../sdk/HostUi.svelte';
	import { call, messageOf } from './api.js';
	import { backendHref, backendIdsByName, billingNotice, deleteWarning, formatMoney } from './volumes.js';

	let { pluginId = 'runpod-provider' } = $props();

	const apiBase = $derived(`/api/plugins/${pluginId}`);

	let loading = $state(true);
	let loadError = $state('');
	let data = $state({ volumes: [], total_monthly_cost: 0, unused_count: 0 });
	let backendIds = $state({});
	let deletingId = $state(null);

	async function load() {
		loading = true;
		loadError = '';
		try {
			const { ok, status, payload } = await call(`${apiBase}/volumes`);
			if (!ok) {
				loadError = messageOf(payload, `Failed to load volumes (${status})`);
				return;
			}
			data = payload;
			await loadBackendIds();
		} catch {
			loadError = 'Could not reach the server.';
		} finally {
			loading = false;
		}
	}

	async function loadBackendIds() {
		try {
			const { ok, payload } = await call('/api/admin/provisioning');
			backendIds = ok ? backendIdsByName(payload?.data?.items) : {};
		} catch {
			backendIds = {};
		}
	}

	async function removeVolume(volume) {
		if (deletingId || volume.in_use) return;
		const host = globalThis.__potionui;
		const confirmed = await host.confirm({
			title: 'Delete volume',
			message: deleteWarning(volume),
			variant: 'danger',
			confirmLabel: 'Delete'
		});
		if (!confirmed) return;
		deletingId = volume.id;
		try {
			const { ok, status, payload } = await call(`${apiBase}/volumes/${encodeURIComponent(volume.id)}`, {
				method: 'DELETE'
			});
			if (!ok) {
				host.notifications.toast('error', messageOf(payload, `Delete failed (${status})`));
				return;
			}
			host.notifications.toast('success', `Deleted ${volume.name}`);
			await load();
		} catch {
			host.notifications.toast('error', 'Could not reach the server.');
		} finally {
			deletingId = null;
		}
	}

	onMount(load);
</script>

<div class="vol-wrap">
	{#if loading && data.volumes.length === 0}
		<div class="vol-loading"><HostUi name="Spinner" props={{ size: 'sm' }} />Loading volumes</div>
	{:else if loadError}
		<HostUi name="LoadErrorState" props={{ message: loadError, onRetry: load, retrying: loading }} />
	{:else if data.volumes.length === 0}
		<HostUi
			name="EmptyState"
			props={{
				title: 'No volumes',
				description: 'A volume keeps your models between rentals. It is created when you rent with "New volume".',
				icon: 'database',
				compact: true
			}}
		/>
	{:else}
		<div class="vol-notice">
			<HostUi name="Alert" props={{ variant: 'warning', density: 'compact', icon: true }}>
				{billingNotice(data.total_monthly_cost, data.volumes.length, data.unused_count)}
			</HostUi>
		</div>
		<div class="vol-table" data-runpod-volumes>
			<div class="vol-row vol-head">
				<span>Name</span>
				<span>Data center</span>
				<span>Size</span>
				<span>Monthly (est.)</span>
				<span>In use by</span>
				<span></span>
			</div>
			{#each data.volumes as volume (volume.id)}
				<div class="vol-row">
					<span class="vol-name">{volume.name}</span>
					<span class="mono">{volume.data_center_id}</span>
					<span class="mono">{volume.size_gb} GB</span>
					<span class="mono">{formatMoney(volume.monthly_cost)}</span>
					<span class="vol-users">
						{#each volume.used_by as user (user.kind + user.name)}
							{#if user.kind === 'backend' && backendIds[user.name]}
								<a class="vol-link" href={backendHref(backendIds[user.name])}>{user.name}</a>
							{:else}
								<span class="vol-user">{user.name}</span>
							{/if}
						{:else}
							<HostUi name="Badge" props={{ variant: 'warning', size: 'sm' }}>Unused</HostUi>
						{/each}
					</span>
					<span class="vol-actions">
						<HostUi
							name="IconButton"
							props={{
								icon: 'trash',
								label: volume.in_use ? 'In use, terminate its rental first' : 'Delete volume',
								size: 'sm',
								loading: deletingId === volume.id,
								disabled: volume.in_use || !!deletingId,
								onclick: () => removeVolume(volume)
							}}
						/>
					</span>
				</div>
			{/each}
		</div>
		<p class="vol-foot">Monthly cost is an estimate from RunPod's published storage rates.</p>
	{/if}
</div>

<style>
	.vol-wrap {
		width: 100%;
		max-width: 56rem;
		padding: 4px 0;
	}
	.mono {
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		font-variant-numeric: tabular-nums;
		font-size: 12px;
		color: rgb(var(--fg-muted, 169 174 184));
	}
	.vol-loading {
		display: flex;
		align-items: center;
		gap: 8px;
		padding: 20px 0;
		color: rgb(var(--fg-muted, 169 174 184));
		font-size: 12px;
	}
	.vol-notice {
		margin-bottom: 12px;
	}
	.vol-table {
		border: 1px solid rgb(var(--line, 36 38 44));
		border-radius: 6px;
		background: rgb(var(--surface-1, 22 24 28));
	}
	.vol-row {
		display: grid;
		grid-template-columns: minmax(120px, 2fr) 110px 90px 110px minmax(120px, 2fr) 40px;
		align-items: center;
		gap: 14px;
		padding: 12px 16px;
	}
	.vol-row + .vol-row {
		border-top: 1px solid rgb(var(--line, 36 38 44));
	}
	.vol-head {
		border-radius: 6px 6px 0 0;
		background: rgb(var(--canvas, 12 13 15));
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		font-size: 10px;
		text-transform: uppercase;
		letter-spacing: 0.06em;
		color: rgb(var(--fg-subtle, 122 128 144));
		padding-top: 8px;
		padding-bottom: 8px;
	}
	.vol-name {
		font-size: 13px;
		color: rgb(var(--fg, 232 234 237));
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
	}
	.vol-users {
		display: flex;
		flex-wrap: wrap;
		gap: 4px 10px;
		min-width: 0;
		font-size: 13px;
	}
	.vol-link {
		color: rgb(var(--signal, 96 165 250));
		text-decoration: none;
	}
	.vol-link:hover {
		text-decoration: underline;
	}
	.vol-user {
		color: rgb(var(--fg-muted, 169 174 184));
	}
	.vol-actions {
		display: flex;
		justify-content: flex-end;
	}
	.vol-foot {
		margin-top: 8px;
		font-size: 12px;
		color: rgb(var(--fg-subtle, 122 128 144));
	}

	@media (max-width: 720px) {
		.vol-row {
			grid-template-columns: minmax(0, 1fr) 40px;
		}
		.vol-head {
			display: none;
		}
		.vol-row > span:not(.vol-name):not(.vol-actions) {
			grid-column: 1 / -1;
		}
	}
</style>
