<script lang="ts">
	import { Spinner } from '$lib/components/ui';
	import Icon from '$lib/components/Icon.svelte';
	import type { ProvisionedCompute } from '$lib/services/admin-api';
	import {
		bringUpSteps,
		filePercent,
		formatBytes,
		formatSpeed,
		isDownloadingPackages,
		packagePercent
	} from './computeCost';
	import { formatClockTime, latestPercent } from './provisionedComputeView';

	let {
		row,
		title,
		subtitle = null
	}: {
		row: ProvisionedCompute;
		title: string;
		subtitle?: string | null;
	} = $props();

	let steps = $derived(bringUpSteps(row));
	let downloading = $derived(isDownloadingPackages(row));
	let percent = $derived(
		downloading && row.package_progress ? packagePercent(row.package_progress) : latestPercent(row.progress)
	);
	let files = $derived(row.package_progress?.files ?? []);
	let failedRow = $derived(row.status === 'failed');
</script>

<div class="space-y-4">
	{#if !failedRow}
		<div class="space-y-2">
			<div class="flex items-start justify-between gap-3">
				<div class="min-w-0">
					<p class="text-sm font-semibold text-fg">{title}</p>
					{#if subtitle}<p class="text-sm text-fg-muted">{subtitle}</p>{/if}
				</div>
				{#if percent !== null}
					<span class="font-mono text-lg font-semibold tabular-nums text-fg">{percent}%</span>
				{/if}
			</div>
			{#if percent !== null}
				<div class="h-1 overflow-hidden rounded bg-surface-3" role="progressbar" aria-valuenow={percent} aria-valuemin={0} aria-valuemax={100}>
					<div class="h-1 rounded bg-signal transition-[width]" style="width: {percent}%"></div>
				</div>
			{/if}
		</div>
	{/if}

	<ol class="space-y-3" data-testid="compute-stepper">
		{#each steps as step, i (step.key)}
			<li class="relative flex gap-3">
				{#if i < steps.length - 1}
					<span class="absolute left-[0.6875rem] top-6 bottom-[-0.75rem] w-px bg-line" aria-hidden="true"></span>
				{/if}
				<span
					class="relative flex h-[1.375rem] w-[1.375rem] flex-shrink-0 items-center justify-center rounded-full border
						{step.state === 'done'
						? 'border-signal bg-signal text-canvas'
						: step.state === 'failed'
							? 'border-danger bg-danger text-canvas'
							: step.state === 'active'
								? 'border-signal text-signal'
								: 'border-line-strong text-fg-subtle'}"
				>
					{#if step.state === 'done'}
						<Icon name="check" className="w-3 h-3" strokeWidth={3} />
					{:else if step.state === 'failed'}
						<Icon name="close" className="w-3 h-3" strokeWidth={3} />
					{:else if step.state === 'active'}
						<Spinner size="sm" />
					{/if}
				</span>
				<div class="flex min-w-0 flex-1 items-start justify-between gap-3">
					<div class="min-w-0">
						<p class="text-sm font-medium {step.state === 'pending' ? 'text-fg-subtle' : 'text-fg'}">{step.label}</p>
						{#if step.detail}
							<p class="text-sm {step.state === 'failed' ? 'text-danger' : 'text-fg-muted'} {step.key === 'download' ? 'font-mono tabular-nums' : ''}">
								{step.detail}
							</p>
						{/if}
					</div>
					{#if step.at}
						<span class="flex-shrink-0 font-mono text-xs tabular-nums text-fg-subtle">{formatClockTime(step.at)}</span>
					{/if}
				</div>
			</li>
		{/each}
	</ol>

	{#if downloading && files.length > 0}
		<ul class="max-h-64 divide-y divide-line overflow-y-auto rounded border border-line" data-testid="compute-file-progress">
			{#each files as file (file.name)}
				{@const filePct = filePercent(file)}
				{@const speed = file.state === 'active' ? formatSpeed(file.speed_bytes_per_sec) : null}
				<li class="space-y-1.5 px-3 py-2">
					<div class="flex items-center gap-2">
						<span class="flex h-4 w-4 flex-shrink-0 items-center justify-center">
							{#if file.state === 'done'}
								<Icon name="check" className="w-3.5 h-3.5 text-success" strokeWidth={3} />
							{:else if file.state === 'failed'}
								<Icon name="close" className="w-3.5 h-3.5 text-danger" strokeWidth={3} />
							{:else if file.state === 'active'}
								<Spinner size="sm" />
							{:else}
								<span class="h-3 w-3 rounded-full border border-line-strong"></span>
							{/if}
						</span>
						<span class="min-w-0 flex-1 truncate text-sm {file.state === 'pending' ? 'text-fg-subtle' : 'text-fg'}">{file.name}</span>
						{#if speed}<span class="flex-shrink-0 font-mono text-xs tabular-nums text-fg-subtle">{speed}</span>{/if}
						{#if file.total_bytes}
							<span class="flex-shrink-0 font-mono text-xs tabular-nums text-fg-subtle">{formatBytes(file.total_bytes)}</span>
						{/if}
					</div>
					{#if file.state === 'active' && filePct !== null}
						<div class="h-1 overflow-hidden rounded bg-surface-3">
							<div class="h-1 rounded bg-signal transition-[width]" style="width: {filePct}%"></div>
						</div>
					{/if}
				</li>
			{/each}
		</ul>
	{/if}
</div>
