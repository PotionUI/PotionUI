<script lang="ts">
	import { Badge, Button, IconButton, Spinner } from '$lib/components/ui';
	import type { ComputeField, ComputeFieldColumn, ComputeFieldOption } from '$lib/services/admin-api';
	import {
		DEFAULT_OFFER_SORT,
		chipParts,
		formatCell,
		formatMoney,
		groupOffers,
		isOutOfStock,
		nextSort,
		stockBars,
		stockLabel,
		stockLevel,
		type OfferSort
	} from './offerTable';

	let {
		field,
		options,
		value,
		loading = false,
		filtered = false,
		caption = '',
		idPrefix = 'offers',
		onSelect,
		onRefresh,
		onResetFilters
	}: {
		field: ComputeField;
		options: ComputeFieldOption[];
		value: string;
		loading?: boolean;
		filtered?: boolean;
		caption?: string;
		idPrefix?: string;
		onSelect: (value: string) => void;
		onRefresh?: () => void;
		onResetFilters?: () => void;
	} = $props();

	let sort = $state<OfferSort>(DEFAULT_OFFER_SORT);

	const columns = $derived(field.columns ?? []);
	const groups = $derived(groupOffers(field, options, sort));
	const flat = $derived(groups.flatMap((g) => g.rows));
	const tabbable = $derived(flat.some((o) => o.value === value) ? value : (flat[0]?.value ?? ''));
	const template = $derived(
		['1.5rem', ...columns.map((c) => columnWidth(c))].join(' ')
	);
	const priceColumn = $derived(columns.find((c) => c.kind === 'money_hr') ?? null);
	const phoneSecondary = $derived(columns.filter((c) => c.kind !== 'money_hr' && c !== columns[0] && c.kind !== 'chips').slice(0, 2));

	function columnWidth(column: ComputeFieldColumn): string {
		switch (column.kind) {
			case 'gb':
				return '4.5rem';
			case 'money_hr':
				return '6rem';
			case 'stock':
				return '8rem';
			case 'percent':
				return '5.5rem';
			case 'rate':
				return '6rem';
			case 'chips':
				return 'minmax(9rem,1.2fr)';
			default:
				return column === columns[0] ? 'minmax(8rem,1.6fr)' : 'minmax(4.5rem,0.7fr)';
		}
	}

	function arrow(column: ComputeFieldColumn): string {
		if (sort.key !== column.key && !(sort.key === null && column === priceColumn)) return '';
		const direction = sort.key === null ? 'asc' : sort.direction;
		return direction === 'asc' ? '↑' : '↓';
	}

	function handleKeydown(event: KeyboardEvent, index: number) {
		const step = event.key === 'ArrowDown' || event.key === 'ArrowRight' ? 1 : event.key === 'ArrowUp' || event.key === 'ArrowLeft' ? -1 : 0;
		if (!step || flat.length === 0) return;
		event.preventDefault();
		const next = flat[(index + step + flat.length) % flat.length];
		onSelect(next.value);
		const group = (event.currentTarget as HTMLElement).closest('[role="radiogroup"]');
		Array.from(group?.querySelectorAll<HTMLElement>('[data-offer]') ?? [])
			.find((el) => el.dataset.offer === next.value)
			?.focus();
	}
</script>

<div class="overflow-hidden rounded-lg border border-line bg-surface-1" data-testid="offer-table">
	{#if loading && options.length === 0}
		<div class="flex items-center gap-2 border-b border-line px-4 py-2.5 text-sm text-fg-muted" role="status">
			<Spinner size="sm" />
			Checking live stock…
		</div>
		{#each Array(6) as _, i (i)}
			<div class="flex items-center gap-4 border-b border-line px-4 py-3.5 last:border-b-0" aria-hidden="true">
				<span class="h-4 w-4 rounded-full bg-surface-2"></span>
				<span class="h-3 w-40 animate-pulse rounded bg-surface-2"></span>
				<span class="ml-auto h-3 w-24 animate-pulse rounded bg-surface-2"></span>
			</div>
		{/each}
	{:else if options.length === 0}
		<div class="px-4 py-8 text-center text-sm text-fg-muted">
			{filtered ? 'No GPUs match these filters.' : 'No GPUs are offered right now.'}
			{#if filtered && onResetFilters}
				<div class="mt-3"><Button variant="secondary" size="sm" onclick={onResetFilters}>Clear filters</Button></div>
			{/if}
		</div>
	{:else}
		<div
			class="hidden items-center gap-3 border-b border-line bg-surface-2/40 px-4 py-2 md:grid"
			style="grid-template-columns: {template}"
			role="presentation"
		>
			<span></span>
			{#each columns as column (column.key)}
				<button
					type="button"
					class="flex items-center gap-1 text-left font-mono text-xs uppercase tracking-[0.06em] text-fg-subtle hover:text-fg"
					onclick={() => (sort = nextSort(sort, column.key))}
				>
					{column.label}
					<span class="text-signal" aria-hidden="true">{arrow(column)}</span>
				</button>
			{/each}
		</div>

		<div role="radiogroup" aria-label={field.label} class="{loading ? 'opacity-60' : ''} transition-opacity">
			{#each groups as group (group.key)}
				{#if group.label}
					<div class="flex items-baseline gap-2 border-b border-line bg-surface-1 px-4 pb-1.5 pt-3">
						<span
							class="font-mono text-xs font-semibold uppercase tracking-[0.06em] {group.tone === 'success'
								? 'text-success'
								: group.tone === 'danger'
									? 'text-danger'
									: 'text-fg-muted'}">{group.label}</span
						>
						<span class="font-mono text-xs tabular-nums text-fg-subtle">{group.rows.length}</span>
						{#if group.detail}<span class="text-xs text-fg-subtle">{group.detail}</span>{/if}
					</div>
				{/if}
				{#each group.rows as option (option.value)}
					{@const selected = option.value === value}
					{@const out = isOutOfStock(option, columns)}
					{@const index = flat.indexOf(option)}
					<button
						type="button"
						role="radio"
						aria-checked={selected}
						tabindex={option.value === tabbable ? 0 : -1}
						data-offer={option.value}
						id="{idPrefix}-{option.value}"
						class="relative block w-full border-b border-line px-4 py-2.5 text-left transition-colors last:border-b-0 hover:bg-surface-2 {selected
							? 'bg-signal/10 hover:bg-signal/10'
							: ''} {out && !selected ? 'text-fg-muted' : 'text-fg'}"
						onclick={() => onSelect(option.value)}
						onkeydown={(e) => handleKeydown(e, index)}
					>
						{#if selected}<span class="absolute inset-y-0 left-0 w-0.5 bg-signal" aria-hidden="true"></span>{/if}

						<span class="hidden items-center gap-3 md:grid" style="grid-template-columns: {template}">
							<span class="relative h-4 w-4 rounded-full border-[1.5px] {selected ? 'border-signal' : 'border-line-hover'}" aria-hidden="true">
								{#if selected}<span class="absolute inset-[2.5px] rounded-full bg-signal"></span>{/if}
							</span>
							{#each columns as column, c (column.key)}
								{@const cell = option.cells?.[column.key]}
								{#if column.kind === 'stock'}
									{@const level = stockLevel(cell)}
									<span class="flex items-center gap-2 text-sm">
										{#if level === 'out'}
											<Badge variant="danger" size="sm">Out of stock</Badge>
										{:else}
											<span class="flex items-end gap-0.5" aria-hidden="true">
												{#each [1, 2, 3] as bar (bar)}
													<span
														class="w-1 rounded-sm {bar <= stockBars(level)
															? level === 'high'
																? 'bg-success'
																: 'bg-warning'
															: 'bg-line-strong'}"
														style="height: {bar * 4 + 2}px"
													></span>
												{/each}
											</span>
											{stockLabel(level)}
										{/if}
									</span>
								{:else if column.kind === 'chips'}
									{@const parts = chipParts(cell)}
									<span class="flex flex-wrap items-center gap-1">
										{#each parts.shown as chip (chip)}
											<span class="rounded border border-line bg-surface-2 px-1.5 font-mono text-xs text-fg-muted">{chip}</span>
										{/each}
										{#if parts.more > 0}<span class="font-mono text-xs text-fg-subtle">+{parts.more}</span>{/if}
										{#if parts.shown.length === 0}<span class="text-sm text-fg-subtle">None</span>{/if}
									</span>
								{:else if column.kind === 'money_hr'}
									<span class="font-mono text-sm tabular-nums">
										{#if typeof cell === 'number'}
											<span class="font-semibold">{formatMoney(cell)}</span><span class="text-fg-subtle">/hr</span>
										{:else}—{/if}
									</span>
								{:else if c === 0}
									<span class="truncate text-sm font-semibold">{formatCell(column.kind, cell) === '—' ? option.label : formatCell(column.kind, cell)}</span>
								{:else}
									<span class="font-mono text-sm tabular-nums text-fg-muted">{formatCell(column.kind, cell)}</span>
								{/if}
							{/each}
						</span>

						<span class="flex items-start gap-3 md:hidden">
							<span class="relative mt-0.5 h-4 w-4 flex-shrink-0 rounded-full border-[1.5px] {selected ? 'border-signal' : 'border-line-hover'}" aria-hidden="true">
								{#if selected}<span class="absolute inset-[2.5px] rounded-full bg-signal"></span>{/if}
							</span>
							<span class="min-w-0 flex-1">
								<span class="flex items-baseline justify-between gap-3">
									<span class="truncate text-sm font-semibold">{formatCell('text', option.cells?.[columns[0]?.key]) === '—' ? option.label : formatCell('text', option.cells?.[columns[0]?.key])}</span>
									{#if priceColumn}
										<span class="font-mono text-sm tabular-nums">
											{#if typeof option.cells?.[priceColumn.key] === 'number'}
												<span class="font-semibold">{formatCell('money_hr', option.cells?.[priceColumn.key])}</span><span class="text-fg-subtle">/hr</span>
											{:else}—{/if}
										</span>
									{/if}
								</span>
								<span class="mt-1 flex items-center justify-between gap-3 text-sm text-fg-muted">
									<span class="font-mono tabular-nums">
										{#each phoneSecondary.filter((c) => c.kind !== 'stock') as column, i (column.key)}{i > 0 ? ' · ' : ''}{formatCell(column.kind, option.cells?.[column.key])}{/each}
									</span>
									{#if columns.some((c) => c.kind === 'stock')}
										{#if out}
											<Badge variant="danger" size="sm">Out of stock</Badge>
										{:else}
											<span>{stockLabel(stockLevel(option.cells?.[columns.find((c) => c.kind === 'stock')!.key]))}</span>
										{/if}
									{/if}
								</span>
							</span>
						</span>
					</button>
				{/each}
			{/each}
		</div>

		<div class="flex items-center justify-between gap-3 border-t border-line px-4 py-2 text-xs text-fg-subtle">
			<span>{caption}</span>
			{#if onRefresh}
				<IconButton icon="refresh" label="Refresh offers" size="sm" {loading} onclick={onRefresh} />
			{/if}
		</div>
	{/if}
</div>
