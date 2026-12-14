<script lang="ts">
	import { DetailSection } from '$lib/components/detail';
	import { Input, Switch } from '$lib/components/ui';
	import { IDLE_STOP_KEY, normalizeIdleStopMinutes, parseIdleStopInput } from './idleStop';
	import { REMOTE_AUTO_FETCH_KEY, normalizeRemoteAutoFetch } from './remoteAutoFetch';
	import { BACKEND_PIN_USERS_KEY, normalizeBackendPinUsers } from './backendPinUsers';
	import { FAILURE_ALERT_CATEGORIES, normalizeCategories, toggleCategory } from './failureAlerts';

	let {
		settings,
		onSettingChange
	}: { settings: Record<string, any>; onSettingChange: (key: string, value: unknown) => void } = $props();

	let idleStopMinutes = $derived(normalizeIdleStopMinutes(settings[IDLE_STOP_KEY]));
	let remoteAutoFetch = $derived(normalizeRemoteAutoFetch(settings[REMOTE_AUTO_FETCH_KEY]));
	let backendPinUsers = $derived(normalizeBackendPinUsers(settings[BACKEND_PIN_USERS_KEY]));
	let alertsEnabled = $derived(Boolean(settings.notify_admins_on_generation_failure));
	let alertCategories = $derived(normalizeCategories(settings.notify_admins_on_generation_failure_categories));
</script>

<DetailSection label="Generation" padded={false}>
	<div class="px-4 sm:px-5 divide-y divide-line">
		<div class="py-4 flex items-start justify-between gap-6">
			<div>
				<label for="workbench-single-result-gallery" class="block text-sm font-medium text-fg mb-1">
					Show gallery for single-output runs
				</label>
				<p class="text-sm text-fg-muted">
					When off, a run that produced one image or video fills the workbench without a gallery
					strip below it.
				</p>
			</div>
			<Switch
				id="workbench-single-result-gallery"
				label="Show gallery for single-output runs"
				checked={settings.workbench_single_result_gallery || false}
				onchange={(checked) => onSettingChange('workbench_single_result_gallery', checked)}
			/>
		</div>
		<div class="py-4 flex items-start justify-between gap-6">
			<div>
				<label for="compare-confirm-above" class="block text-sm font-medium text-fg mb-1">
					Confirm X/Y grids above (cells)
				</label>
				<p class="text-sm text-fg-muted">
					A comparison with more cells than this asks the user to confirm before it runs. The
					hard cap is 100 cells.
				</p>
			</div>
			<input
				id="compare-confirm-above"
				type="number"
				min="1"
				max="100"
				step="1"
				class="input w-24 font-mono tabular-nums"
				value={settings.compare_confirm_above ?? 24}
				onchange={(event) => {
					const next = Math.round(Number(event.currentTarget.value));
					if (Number.isFinite(next) && next >= 1) onSettingChange('compare_confirm_above', Math.min(next, 100));
				}}
			/>
		</div>
		<div class="py-4 flex items-start justify-between gap-6">
			<div>
				<label for="remote-auto-fetch-models" class="block text-sm font-medium text-fg mb-1">
					Remote GPUs fetch their own models
				</label>
				<p class="text-sm text-fg-muted">
					A remote GPU downloads the models a generation needs instead of waiting for a manual sync.
				</p>
			</div>
			<Switch
				id="remote-auto-fetch-models"
				label="Remote GPUs fetch their own models"
				checked={remoteAutoFetch}
				onchange={(checked) => onSettingChange(REMOTE_AUTO_FETCH_KEY, checked)}
			/>
		</div>
		<div class="py-4 flex items-start justify-between gap-6">
			<div>
				<label for="generation-backend-pin-users" class="block text-sm font-medium text-fg mb-1">
					Let users choose the backend
				</label>
				<p class="text-sm text-fg-muted">
					Users and their MCP connections can send a generation to a specific backend. Admins always can.
				</p>
			</div>
			<Switch
				id="generation-backend-pin-users"
				label="Let users choose the backend"
				checked={backendPinUsers}
				onchange={(checked) => onSettingChange(BACKEND_PIN_USERS_KEY, checked)}
			/>
		</div>
		<div class="py-4 flex items-start justify-between gap-6">
			<div>
				<label for="provisioning-idle-stop" class="block text-sm font-medium text-fg mb-1">
					Stop idle rented compute
				</label>
				<p class="text-sm text-fg-muted">
					Stops a rented GPU after this many minutes without work. 0 keeps it running.
				</p>
			</div>
			<div class="flex items-center gap-2 flex-shrink-0">
				<Input
					id="provisioning-idle-stop"
					type="number"
					min={0}
					step={1}
					class="w-24 font-mono tabular-nums"
					value={String(idleStopMinutes)}
					onchange={(event: Event) => {
						const input = event.currentTarget as HTMLInputElement;
						const next = parseIdleStopInput(input.value);
						if (next === null) {
							input.value = String(idleStopMinutes);
							return;
						}
						input.value = String(next);
						onSettingChange(IDLE_STOP_KEY, next);
					}}
				/>
				<span class="font-mono tabular-nums text-sm text-fg-muted">min</span>
			</div>
		</div>
		<div class="py-4 space-y-4">
			<div class="flex items-start justify-between gap-6">
				<div>
					<label for="notify-admins-generation-failure" class="block text-sm font-medium text-fg mb-1">
						Notify admins about failed generations
					</label>
					<p class="text-sm text-fg-muted">
						Every admin gets a notification when any user's generation fails, linking to the
						failure in Admin → Generations.
					</p>
				</div>
				<Switch
					id="notify-admins-generation-failure"
					label="Notify admins about failed generations"
					checked={alertsEnabled}
					onchange={(checked) => onSettingChange('notify_admins_on_generation_failure', checked)}
				/>
			</div>
			{#if alertsEnabled}
				<div>
					<p class="text-sm font-medium text-fg mb-1">Error categories</p>
					<p class="text-sm text-fg-muted mb-2">
						{alertCategories.length === 0
							? 'None selected: every failure notifies.'
							: 'Only failures in the selected categories notify.'}
					</p>
					<div class="flex flex-wrap gap-1.5">
						{#each FAILURE_ALERT_CATEGORIES as category (category.value)}
							<button
								type="button"
								class="px-2 py-1 text-xs rounded border transition-colors {alertCategories.includes(
									category.value
								)
									? 'bg-signal/10 text-signal border-signal/25'
									: 'text-fg-muted border-line-strong hover:text-fg hover:border-line-hover'}"
								aria-pressed={alertCategories.includes(category.value)}
								onclick={() =>
									onSettingChange(
										'notify_admins_on_generation_failure_categories',
										toggleCategory(alertCategories, category.value)
									)}
							>
								{category.label}
							</button>
						{/each}
					</div>
				</div>
			{/if}
		</div>
	</div>
</DetailSection>
