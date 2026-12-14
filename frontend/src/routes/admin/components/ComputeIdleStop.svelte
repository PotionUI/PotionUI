<script lang="ts">
	import { Switch } from '$lib/components/ui';
	import { idleChoices, idleSentence, idleView } from './computeCost';
	import type { ProvisionedCompute } from '$lib/services/admin-api';

	let {
		row,
		globalMinutes,
		now,
		busy = false,
		onChange
	}: {
		row: ProvisionedCompute;
		globalMinutes: number;
		now: number;
		busy?: boolean;
		onChange: (minutes: number | null) => void;
	} = $props();

	const DEFAULT_ENABLED_MINUTES = 15;

	let view = $derived(idleView(row, globalMinutes, now));
	let choices = $derived(idleChoices(view.minutes));

	function toggle(checked: boolean) {
		if (!checked) {
			onChange(0);
			return;
		}
		onChange(globalMinutes > 0 ? null : DEFAULT_ENABLED_MINUTES);
	}

	function pick(event: Event) {
		const value = Number((event.currentTarget as HTMLSelectElement).value);
		if (Number.isFinite(value)) onChange(value);
	}
</script>

<div class="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-line bg-surface-1 px-4 py-3" data-testid="compute-idle-stop">
	<div class="flex min-w-0 items-center gap-3">
		<Switch checked={view.enabled} label="Stop when idle" disabled={busy} onchange={toggle} />
		<div class="min-w-0">
			<p class="text-sm font-medium text-fg">Stop when idle</p>
			<p class="text-sm text-fg-muted">{idleSentence(view)}</p>
		</div>
	</div>
	{#if view.enabled}
		<select
			class="input w-28 py-1 font-mono text-xs tabular-nums"
			aria-label="Minutes without work before this GPU stops"
			value={String(view.minutes)}
			disabled={busy}
			onchange={pick}
		>
			{#each choices as minutes (minutes)}
				<option value={String(minutes)}>{minutes} min</option>
			{/each}
		</select>
	{/if}
</div>
