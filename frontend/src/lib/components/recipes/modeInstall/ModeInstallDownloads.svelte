<script lang="ts">
	import { Button } from '$lib/components/ui';
	import type { ModeDownloadProgress } from '$lib/services/api/recipeModes';
	import {
		aggregateDownloadBytes,
		downloadFileLabel,
		fileProgressPercent,
		formatEtaLeft,
		formatSpeed,
		sizeLabel
	} from './modeInstallModel';

	let {
		progress,
		cancelBusy = false,
		cancelError = '',
		onCancel
	}: {
		progress: ModeDownloadProgress;
		cancelBusy?: boolean;
		cancelError?: string;
		onCancel: () => void;
	} = $props();

	const totals = $derived(aggregateDownloadBytes(progress));
	const percent = $derived(totals.total > 0 ? Math.min(100, (totals.done / totals.total) * 100) : 0);
	const speedLine = $derived.by(() => {
		const parts: string[] = [];
		if (progress.speed_bytes_per_sec) parts.push(formatSpeed(progress.speed_bytes_per_sec));
		if (progress.eta_seconds != null) parts.push(formatEtaLeft(progress.eta_seconds));
		return parts.join(' · ');
	});
</script>

<div class="mode-downloads rounded-lg border border-line bg-surface-1 p-5" data-mode-downloads>
	<div class="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1">
		<div class="font-mono tabular-nums">
			<span class="text-xl text-fg">{sizeLabel(totals.done)}</span>
			<span class="ml-1 text-sm text-fg-muted">of {sizeLabel(totals.total)}</span>
		</div>
		{#if speedLine}
			<span class="font-mono text-sm tabular-nums text-fg-muted" data-download-speed>{speedLine}</span>
		{/if}
	</div>
	<div
		class="mt-3 h-1.5 overflow-hidden rounded-sm bg-surface-3"
		role="progressbar"
		aria-valuemin="0"
		aria-valuemax="100"
		aria-valuenow={Math.round(percent)}
		aria-label="Download progress"
	>
		<div class="h-full bg-signal-solid transition-all duration-300" style="width: {percent}%"></div>
	</div>

	<ul class="mt-3 divide-y divide-line">
		{#each progress.files as file (file.slot_id)}
			<li class="download-file items-center gap-x-4 gap-y-1.5 py-2.5" data-download-file={file.slot_id}>
				<div class="min-w-0">
					<div class="truncate text-base text-fg">{file.display_name}</div>
					{#if file.size_bytes != null}
						<div class="font-mono text-sm tabular-nums text-fg-muted">{sizeLabel(file.size_bytes)}</div>
					{/if}
				</div>
				<div class="download-file-bar h-1 overflow-hidden rounded-sm bg-surface-3">
					<div
						class="h-full bg-signal-solid transition-all duration-300"
						style="width: {file.status === 'completed' ? 100 : fileProgressPercent(file)}%"
					></div>
				</div>
				<span
					class="download-file-label whitespace-nowrap text-right font-mono text-sm tabular-nums {file.status === 'completed'
						? 'text-success'
						: file.status === 'failed'
							? 'text-danger'
							: 'text-fg-muted'}"
				>
					{downloadFileLabel(file)}
				</span>
			</li>
		{/each}
	</ul>

	<div class="download-footer mt-2 border-t border-line pt-4">
		<p class="text-sm text-fg-muted">
			Two files at a time. If you cancel, finished files stay and the rest resume next time.
		</p>
		<div class="download-cancel">
			<Button variant="secondary" size="sm" loading={cancelBusy} onclick={onCancel}>Cancel download</Button>
		</div>
	</div>
	{#if cancelError}
		<p class="mt-2 text-sm text-danger">{cancelError}</p>
	{/if}
</div>

<style>
	.mode-downloads {
		container-type: inline-size;
	}

	.download-file {
		display: grid;
		grid-template-columns: minmax(0, 1fr) minmax(0, 160px) 56px;
	}

	.download-footer {
		display: flex;
		flex-direction: column;
		align-items: flex-start;
		gap: 0.75rem;
	}

	@container (min-width: 28rem) {
		.download-footer {
			flex-direction: row;
			align-items: center;
			justify-content: space-between;
			gap: 1rem;
		}

		.download-cancel {
			flex-shrink: 0;
		}
	}

	@container (max-width: 27.99rem) {
		.download-file {
			grid-template-columns: minmax(0, 1fr) auto;
		}

		.download-file-bar {
			grid-column: 1 / -1;
			grid-row: 2;
		}
	}
</style>
