<script lang="ts">
	import { onMount, untrack } from 'svelte';
	import { page } from '$app/stores';
	import { goto } from '$app/navigation';
	import * as adminApi from '$lib/services/admin-api';
	import type { AdminGenerationDetailResult, AdminGenerationListItem } from '$lib/services/admin-api';
	import type { User } from '$lib/stores/auth';
	import { debounce } from '$lib/utils/time';
	import { timeAgo, parseServerDate } from '$lib/utils/relativeTime';
	import { toasts } from '$lib/stores/toast';
	import { confirmDialog } from '$lib/stores/confirm';
	import { logger, getApiErrorMessage } from '$lib/utils/logger';
	import Icon from '$lib/components/Icon.svelte';
	import Tooltip from '$lib/components/Tooltip.svelte';
	import LibraryShell from '$lib/components/library/LibraryShell.svelte';
	import LibraryFilterBar from '$lib/components/library/LibraryFilterBar.svelte';
	import { Badge, Button, EmptyState, LoadErrorState, Spinner } from '$lib/components/ui';
	import { DataTable, StatusCell, TablePager, pageCount, type SortState } from '$lib/components/table';
	import { selectPage, clearAll } from '$lib/components/table/selection';
	import SelectionActionBar from '$lib/components/collections/SelectionActionBar.svelte';
	import CostValue from './CostValue.svelte';
	import GenerationRunReport from './GenerationRunReport.svelte';
	import RunningGenerationsPanel from './RunningGenerationsPanel.svelte';
	import { HeaderSegmented } from '$lib/components/page-header';
	import MediaToolsActivity from './activity/MediaToolsActivity.svelte';
	import { createVisiblePoll } from '$lib/utils/visiblePoll';
	import { getMediaToolPool, type MediaToolPool } from '$lib/services/api/mediaToolsPool';
	import { POOL_POLL_MS } from './activity/mediaToolsPool';
	import type { LibrarySectionMeta } from '$lib/components/library/librarySection';
	import GenerationsFiltersPopover from './GenerationsFiltersPopover.svelte';
	import { GENERATION_LIBRARY_SECTIONS, sectionFromStatus, statusFromSection, type GenerationSection } from './generations/generationsSections';
	import { categoryLabel, durationFor, presetTitleFor, sortByFromSortState, sortStateFromSortBy } from './generations/generationsColumns';
	import { modeLabel } from '$lib/utils/modeLabel.svelte';
	import { backendLabel, loadBackendNames, type BackendNames } from './generations/backendLabel';
	import {
		GENERATION_SORT_OPTIONS,
		generationsFilterChips,
		generationsSortParams,
		type GenerationSortBy,
		type GenerationsFilters,
		generationsFilters
	} from './generationsFilters';

	type ActivitySection = 'generations' | 'media_tools';

	const ACTIVITY_SECTIONS: readonly LibrarySectionMeta<ActivitySection>[] = [
		{ id: 'generations', label: 'Generations', icon: 'generation' },
		{ id: 'media_tools', label: 'Media tools', icon: 'film' }
	];

	const STATUS_FACET_LABELS: Record<GenerationSection, string> = {
		all: 'All',
		completed: 'Completed',
		running: 'Running',
		failed: 'Failed',
		cancelled: 'Cancelled'
	};

	const FILTER_PARAM_KEYS = ['q', 'status', 'category', 'user', 'from', 'to', 'sort_by'];

	const STATUS_TONE: Record<string, 'success' | 'info' | 'muted' | 'danger' | 'warning'> = {
		completed: 'success',
		running: 'info',
		pending: 'muted',
		failed: 'danger',
		cancelled: 'warning'
	};

	let generations = $state<AdminGenerationListItem[]>([]);
	let total = $state(0);
	let pageIndex = $state(1);
	let pageSize = $state(25);
	let listLoading = $state(true);
	let listError = $state<string | null>(null);
	let lastFiltersKey = '';

	let users = $state<User[]>([]);
	let usersById = $derived(new Map(users.map((u) => [u.id, u])));

	let selected = $state<Set<string>>(new Set());
	let bulkDeleting = $state(false);

	let detail = $state<AdminGenerationDetailResult | null>(null);
	let detailLoading = $state(false);
	let detailError = $state<string | null>(null);
	let detailRequestVersion = 0;
	let lastViewId: string | null = null;

	const viewId = $derived($page.url.searchParams.get('id'));
	const detailOpen = $derived(!!viewId);

	const filters = $derived(generationsFilters.fromSearchParams($page.url.searchParams));
	const filtersKey = $derived(JSON.stringify(filters));
	const activeFilterCount = $derived(generationsFilters.activeCount(filters));
	const chips = $derived(generationsFilterChips(filters, (userId) => usersById.get(userId)?.username ?? userId));
	const section = $derived(sectionFromStatus(filters.status));
	const sort = $derived(sortStateFromSortBy(filters.sortBy));

	let sectionCountsCache = $state<Partial<Record<GenerationSection, number>>>({});
	const view = $derived($page.url.searchParams.get('view') === 'media_tools' ? 'media_tools' : 'generations');
	const onMediaTools = $derived(view === 'media_tools');
	const shellSection = $derived<ActivitySection>(view);

	let pool = $state<MediaToolPool | null>(null);
	let poolLoaded = $state(false);
	let poolError = $state<string | null>(null);

	async function loadPool() {
		try {
			pool = await getMediaToolPool();
			poolError = null;
		} catch (e) {
			logger.error('Failed to load the media tools pool:', e);
			poolError = e instanceof Error ? e.message : 'Could not load the media tools pool.';
		} finally {
			poolLoaded = true;
		}
	}

	const poolPoll = createVisiblePoll(loadPool, POOL_POLL_MS);

	const poolCount = $derived(pool ? pool.running + pool.queued : 0);
	const shellCounts = $derived<Partial<Record<ActivitySection, number>>>({
		generations: sectionCountsCache.running,
		media_tools: poolCount
	});

	const shownTotal = $derived(section === 'running' ? (sectionCountsCache.running ?? 0) : total);
	const shellTotal = $derived(onMediaTools ? poolCount : shownTotal);

	$effect(() => {
		if (filtersKey !== lastFiltersKey) {
			lastFiltersKey = filtersKey;
			pageIndex = 1;
			void loadGenerations();
		}
	});

	$effect(() => {
		if (viewId === untrack(() => lastViewId)) return;
		lastViewId = viewId;
		untrack(() => {
			detail = null;
			detailError = null;
			selected = new Set();
			if (viewId) void loadDetail(viewId);
		});
	});

	onMount(() => {
		void loadPool();
		poolPoll.start();
		return () => poolPoll.stop();
	});

	let backendNames = $state<BackendNames | null>(null);

	onMount(() => {
		void loadBackendNames(adminApi.getBackends).then((names) => (backendNames = names));
	});

	onMount(async () => {
		const usersResponse = await adminApi.getUsers();
		if (usersResponse.success && usersResponse.data) users = usersResponse.data;
	});

	async function loadGenerations() {
		if (section === 'running') return;
		listLoading = true;
		listError = null;
		try {
			const sortParams = generationsSortParams(filters.sortBy);
			const response = await adminApi.getAdminGenerations({
				limit: pageSize,
				offset: (pageIndex - 1) * pageSize,
				status: filters.status || undefined,
				category: filters.category || undefined,
				userId: filters.userId || undefined,
				search: filters.q || undefined,
				createdFrom: filters.createdFrom || undefined,
				createdTo: filters.createdTo || undefined,
				sortBy: sortParams.sortBy,
				sortDir: sortParams.sortDir
			});
			if (response.success && response.data) {
				generations = response.data.generations;
				total = response.data.total;
				if (!filters.q && !filters.category && !filters.userId && !filters.createdFrom && !filters.createdTo) {
					sectionCountsCache = { ...sectionCountsCache, [section]: total };
				}
			} else {
				listError = response.message || 'Failed to load generations';
			}
		} catch (e: any) {
			listError = getApiErrorMessage(e, 'Failed to load generations');
		} finally {
			listLoading = false;
		}
	}

	async function loadDetail(id: string) {
		const version = ++detailRequestVersion;
		detailLoading = true;
		detailError = null;
		try {
			const response = await adminApi.getAdminGenerationDetail(id);
			if (version !== detailRequestVersion || id !== viewId) return;
			if (response.success && response.data) {
				detail = response.data;
			} else {
				detailError = response.message || 'Failed to load generation detail';
			}
		} catch (e: any) {
			if (version !== detailRequestVersion || id !== viewId) return;
			detailError = getApiErrorMessage(e, 'Failed to load generation detail');
		} finally {
			if (version === detailRequestVersion && id === viewId) detailLoading = false;
		}
	}

	function usernameFor(userId: string): string {
		return usersById.get(userId)?.username ?? userId;
	}

	function absoluteTime(iso: string | undefined): string {
		if (!iso) return '—';
		const date = parseServerDate(iso);
		if (!date) return '—';
		return date.toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'medium' });
	}

	function applyFilters(next: GenerationsFilters) {
		const url = new URL($page.url);
		for (const key of FILTER_PARAM_KEYS) url.searchParams.delete(key);
		url.searchParams.delete('view');
		for (const [key, value] of generationsFilters.toSearchParams(next)) url.searchParams.set(key, value);
		void goto(url, { replaceState: true, keepFocus: true, noScroll: true });
	}

	const debouncedApplyFilters = debounce(applyFilters, 300);

	function onQueryChange(value: string) {
		debouncedApplyFilters({ ...filters, q: value });
	}

	function onSortChange(value: string) {
		applyFilters({ ...filters, sortBy: value as GenerationSortBy });
	}

	function onTableSortChange(next: SortState | null) {
		applyFilters({ ...filters, sortBy: sortByFromSortState(next) });
	}

	function onPopoverChange(next: GenerationsFilters) {
		applyFilters(next);
	}

	function onRemoveChip(key: string) {
		applyFilters(generationsFilters.clearChip(filters, key));
	}

	function onClearAllFilters() {
		applyFilters(generationsFilters.clearAll(filters));
	}

	function selectSection(id: ActivitySection) {
		if (id === 'media_tools') {
			const url = new URL($page.url);
			for (const key of [...FILTER_PARAM_KEYS, 'id']) url.searchParams.delete(key);
			url.searchParams.set('view', 'media_tools');
			void goto(url, { keepFocus: true, noScroll: true });
			return;
		}
		const url = new URL($page.url);
		url.searchParams.delete('view');
		void goto(url, { keepFocus: true, noScroll: true });
	}

	function selectStatus(id: string) {
		applyFilters({ ...filters, status: statusFromSection(id as GenerationSection) });
	}

	const statusItems = $derived(
		GENERATION_LIBRARY_SECTIONS.map((entry) => ({
			value: entry.id,
			label: STATUS_FACET_LABELS[entry.id],
			count: sectionCountsCache[entry.id]
		}))
	);

	function onRunningCountChange(count: number) {
		sectionCountsCache = { ...untrack(() => sectionCountsCache), running: count };
	}

	function onPageChange(next: number) {
		pageIndex = next;
		void loadGenerations();
	}

	function onPageSizeChange(next: number) {
		pageSize = next;
		pageIndex = 1;
		void loadGenerations();
	}

	function openGenerationId(id: string) {
		const url = new URL($page.url);
		url.searchParams.set('id', id);
		void goto(url);
	}

	function backToList() {
		const url = new URL($page.url);
		url.searchParams.delete('id');
		void goto(url);
	}

	async function handleBulkDelete() {
		const ids = [...selected];
		if (ids.length === 0) return;
		const confirmed = await confirmDialog({
			title: `Delete ${ids.length} generation${ids.length === 1 ? '' : 's'}?`,
			message:
				'Their files are removed from disk. This cannot be undone.',
			variant: 'danger'
		});
		if (!confirmed) return;
		bulkDeleting = true;
		try {
			const response = await adminApi.adminBulkDeleteGenerations(ids);
			if (response.success && response.data) {
				const { deleted_count, failed_count } = response.data;
				if (failed_count > 0) {
					toasts.error(`Deleted ${deleted_count}, failed to delete ${failed_count}`);
				} else {
					toasts.success(`Deleted ${deleted_count} generation${deleted_count === 1 ? '' : 's'}`);
				}
			} else {
				toasts.error(response.message || 'Failed to delete generations');
			}
		} catch (e: any) {
			logger.error('Failed to bulk delete generations:', e);
			toasts.error(getApiErrorMessage(e, 'Failed to delete generations'));
		} finally {
			bulkDeleting = false;
			selected = new Set();
			void loadGenerations();
		}
	}
</script>

{#snippet statusCell(row: AdminGenerationListItem)}
	<StatusCell tone={STATUS_TONE[row.status] ?? 'muted'} label={row.status} />
{/snippet}

{#snippet categoryCell(row: AdminGenerationListItem)}
	<span class="font-mono text-xs {row.error_code ? 'text-danger' : 'text-fg-subtle'}">
		{categoryLabel(row.error_code)}
	</span>
{/snippet}

{#snippet createdCell(row: AdminGenerationListItem)}
	<Tooltip text={absoluteTime(row.created_at)}><span>{timeAgo(row.created_at)}</span></Tooltip>
{/snippet}

{#snippet backendCell(row: AdminGenerationListItem)}
	<span class="flex min-w-0 items-center gap-1.5">
		<span class="truncate">{backendLabel(row.backend_id, backendNames)}</span>
		{#if row.pinned_backend_id}<Badge variant="neutral" size="sm">Pinned</Badge>{/if}
	</span>
{/snippet}

{#snippet costCell(row: AdminGenerationListItem)}
	<CostValue cost={row.cost} class="text-xs" />
{/snippet}

{#snippet ratingCell(row: AdminGenerationListItem)}
	<span class="inline-flex items-center gap-1 justify-end w-full">
		{#if row.is_favorite}<Icon name="star" className="w-3 h-3 text-warning" strokeWidth={2.5} />{/if}
		<span>{row.rating > 0 ? row.rating : '—'}</span>
	</span>
{/snippet}

{#snippet cardBody(row: AdminGenerationListItem)}
	<div class="flex items-center justify-between gap-2 mb-1">
		<span class="truncate text-sm font-semibold text-fg">{presetTitleFor(row)}</span>
		<StatusCell tone={STATUS_TONE[row.status] ?? 'muted'} label={row.status} />
	</div>
	<div class="flex items-center justify-between gap-2 font-mono text-xs text-fg-subtle">
		<span class="truncate">{usernameFor(row.user_id)} · {timeAgo(row.created_at)} · {durationFor(row)}</span>
		{#if row.cost}<CostValue cost={row.cost} class="text-xs" />{/if}
	</div>
	{#if row.backend_id}
		<div class="mt-1 flex items-center gap-1.5 text-xs text-fg-muted">
			<span class="truncate">{backendLabel(row.backend_id, backendNames)}</span>
			{#if row.pinned_backend_id}<Badge variant="neutral" size="sm">Pinned</Badge>{/if}
		</div>
	{/if}
{/snippet}

<LibraryShell
	title="Activity"
	persistKey="admin-generations-library"
	heightClass="h-full"
	sections={ACTIVITY_SECTIONS}
	section={shellSection}
	onSelectSection={selectSection}
	sectionCounts={shellCounts}
	count={shellTotal}
	detailOpen={detailOpen && !onMediaTools}
	filterChips={onMediaTools ? [] : chips}
	{onRemoveChip}
	onClearFilters={onClearAllFilters}
	loadedCount={onMediaTools ? poolCount : section === 'running' ? shownTotal : generations.length}
	total={shellTotal}
>
	{#snippet toolbar()}
		{#if !onMediaTools}
		<LibraryFilterBar
			q={filters.q}
			{onQueryChange}
			searchPlaceholder="Search by user, preset, id…"
			sortBy={filters.sortBy}
			sortOptions={GENERATION_SORT_OPTIONS}
			{onSortChange}
			filterCount={activeFilterCount}
		>
			{#snippet afterSearch()}
				<HeaderSegmented label="Status" items={statusItems} value={section} onchange={selectStatus} />
			{/snippet}
			{#snippet popover(close: () => void)}
				<GenerationsFiltersPopover {filters} {users} onChange={onPopoverChange} onClose={close} />
			{/snippet}
		</LibraryFilterBar>
		{/if}
	{/snippet}

	{#if onMediaTools}
		<div class="flex flex-col gap-3 p-4">
			<MediaToolsActivity {pool} loaded={poolLoaded} loadError={poolError} onReload={loadPool} />
		</div>
	{:else if detailOpen}
		{#if detailLoading && !detail}
			<div class="flex h-full items-center justify-center">
				<Spinner size="lg" />
			</div>
		{:else if detailError && !detail}
			<div class="flex h-full items-center justify-center">
				<EmptyState title="Could not load generation" description={detailError} icon="warning" compact>
					{#snippet actions()}<Button size="sm" variant="secondary" onclick={backToList}>Back to generations</Button>{/snippet}
				</EmptyState>
			</div>
		{:else if detail}
			<GenerationRunReport
				generation={detail.generation}
				report={detail.run_report}
				cost={detail.cost ?? null}
				username={usernameFor(detail.generation.user_id)}
				backLabel="Generations"
				onBack={backToList}
			/>
		{/if}
	{:else}
		<div class="flex flex-col p-4 gap-3">
			<RunningGenerationsPanel
				usernameFor={(userId) => usersById.get(userId)?.username}
				showEmptyState={section === 'running'}
				onCountChange={onRunningCountChange}
			/>
			{#if section !== 'running'}
			<DataTable
				columns={[
					{ key: 'status', label: 'Status', width: '100px', cell: statusCell },
					{ key: 'category', label: 'Category', width: '110px', priority: 2, cell: categoryCell },
					{ key: 'preset', label: 'Preset', width: 'minmax(140px,1fr)', accessor: presetTitleFor },
					{ key: 'mode', label: 'Mode', width: '110px', priority: 1, accessor: (r) => modeLabel(r.mode) || '—' },
					{ key: 'backend', label: 'Backend', width: '120px', priority: 1, cell: backendCell },
					{ key: 'user', label: 'User', width: '100px', priority: 1, accessor: (r) => usernameFor(r.user_id) },
					{ key: 'created', label: 'Created', width: '84px', sortable: true, mono: true, cell: createdCell },
					{ key: 'duration', label: 'Duration', width: '76px', priority: 1, mono: true, accessor: durationFor },
					{ key: 'cost', label: 'Cost', width: '76px', priority: 1, align: 'right', cell: costCell },
					{
						key: 'files',
						label: 'Files',
						width: '56px',
						priority: 1,
						align: 'right',
						mono: true,
						accessor: (r) => r.files?.length ?? 0
					},
					{ key: 'rating', label: 'Rating', width: '64px', priority: 1, align: 'right', cell: ratingCell }
				]}
				rows={generations}
				getRowId={(row) => row.id}
				{sort}
				onSortChange={onTableSortChange}
				onRowClick={(row) => openGenerationId(row.id)}
				selected={selected}
				onSelectedChange={(next) => (selected = next)}
				loading={listLoading}
				isFiltered={activeFilterCount > 0}
				card={cardBody}
			>
				{#snippet emptyState()}
					{#if listError}
						<LoadErrorState title="Could not load generations" message={listError} onRetry={loadGenerations} retrying={listLoading} />
					{:else}
						<EmptyState
							icon="generation"
							title="No generations yet"
							description="Generations show up here once a user runs one."
							compact
						/>
					{/if}
				{/snippet}
				{#snippet filteredEmptyState()}
					<EmptyState
						icon="search"
						title="No generations match your filters"
						description="Try a different search, status, or date range."
						compact
					>
						{#snippet actions()}<Button size="sm" variant="secondary" onclick={onClearAllFilters}>Clear filters</Button>{/snippet}
					</EmptyState>
				{/snippet}
			</DataTable>

			<TablePager
				page={pageIndex}
				pageCount={pageCount(total, pageSize)}
				{pageSize}
				{onPageChange}
				{onPageSizeChange}
			/>
			{/if}
		</div>
	{/if}
</LibraryShell>

<SelectionActionBar
	active={selected.size > 0}
	selectedCount={selected.size}
	totalCount={generations.length}
	onSelectAll={() => (selected = selectPage(selected, generations.map((g) => g.id)))}
	onClearSelection={() => (selected = clearAll())}
	onClose={() => (selected = clearAll())}
>
	<svelte:fragment slot="pinnedActions">
		<button
			class="px-4 py-1.5 bg-danger-solid text-white text-sm rounded hover:bg-danger-solid/90 transition-colors flex items-center gap-2 font-medium disabled:opacity-50"
			disabled={bulkDeleting}
			onclick={handleBulkDelete}
		>
			<Icon name="trash" className="w-4 h-4" />
			{bulkDeleting ? 'Deleting…' : 'Delete'}
		</button>
	</svelte:fragment>
</SelectionActionBar>
