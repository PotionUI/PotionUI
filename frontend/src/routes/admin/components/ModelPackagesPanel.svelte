<script lang="ts">
	import { onMount } from 'svelte';
	import { goto } from '$app/navigation';
	import { page } from '$app/stores';
	import { deleteModelPackage, listModelPackages } from '$lib/services/admin-api';
	import type { ModelPackage } from '$lib/services/admin-api';
	import { getApiErrorMessage } from '$lib/utils/logger';
		import { toasts } from '$lib/stores/toast';
	import { confirmDialog } from '$lib/stores/confirm';
	import { Button, EmptyState, IconButton, LoadErrorState, Spinner } from '$lib/components/ui';
	import LibraryShell from '$lib/components/library/LibraryShell.svelte';
	import { DataTable, type DataTableColumn } from '$lib/components/table';
	import type { LibrarySectionMeta } from '$lib/components/library/librarySection';
	import type { BackendLibrarySection } from './backends/backendsLibrarySections';
	import ModelPackageDetail from './ModelPackageDetail.svelte';
	import { NEW_PACKAGE_ID, readPackageParam, writePackageParam } from './backendsUrlState';
	import { DOWNLOAD_MBPS_SLOW, formatPackageSize, packageDownloadTime, packageSummary } from './modelPackages';

	let {
		sections,
		section,
		onSelectSection
	}: {
		sections: readonly LibrarySectionMeta<BackendLibrarySection>[];
		section: BackendLibrarySection;
		onSelectSection: (id: BackendLibrarySection) => void;
	} = $props();

	let packages = $state<ModelPackage[]>([]);
	let loading = $state(true);
	let loadError = $state<string | null>(null);

	const packageParam = $derived(readPackageParam($page.url.searchParams));
	const detailOpen = $derived(packageParam !== null);
	const openPackage = $derived(
		packageParam && packageParam !== NEW_PACKAGE_ID ? (packages.find((pkg) => pkg.id === packageParam) ?? null) : null
	);

	const columns: DataTableColumn<ModelPackage>[] = [
		{ key: 'name', label: 'Name', width: 'minmax(140px,2fr)', cell: nameCell },
		{ key: 'contents', label: 'Contents', width: 'minmax(160px,1.4fr)', priority: 1, accessor: (pkg) => packageSummary(pkg.items) },
		{ key: 'size', label: 'Size', width: '100px', mono: true, priority: 1, accessor: (pkg) => formatPackageSize(pkg) },
		{
			key: 'download',
			label: 'Download',
			width: '110px',
			mono: true,
			priority: 1,
			accessor: (pkg) => packageDownloadTime(pkg, DOWNLOAD_MBPS_SLOW)
		},
		{ key: 'actions', label: '', width: '84px', align: 'right', cell: rowActions }
	];

	onMount(() => {
		void loadPackages();
	});

	async function loadPackages() {
		loading = true;
		loadError = null;
		try {
			packages = await listModelPackages();
		} catch (e: unknown) {
			loadError = getApiErrorMessage(e, 'Failed to load model packages');
		} finally {
			loading = false;
		}
	}

	function openDetail(packageId: string | null, replaceState = false) {
		void goto(writePackageParam($page.url, packageId), { keepFocus: true, noScroll: true, replaceState });
	}

	function handleSaved(saved: ModelPackage) {
		const known = packages.some((pkg) => pkg.id === saved.id);
		packages = known ? packages.map((pkg) => (pkg.id === saved.id ? saved : pkg)) : [...packages, saved];
		if (packageParam === NEW_PACKAGE_ID) openDetail(saved.id, true);
		void loadPackages();
	}

	function handleDeleted(deleted: ModelPackage) {
		packages = packages.filter((pkg) => pkg.id !== deleted.id);
		openDetail(null);
	}

	async function remove(pkg: ModelPackage) {
		const confirmed = await confirmDialog({
			title: 'Delete package',
			message: `Delete "${pkg.name}"? GPUs that already downloaded its models keep them.`,
			variant: 'danger',
			confirmLabel: 'Delete'
		});
		if (!confirmed) return;
		try {
			await deleteModelPackage(pkg.id);
			await loadPackages();
		} catch (e: unknown) {
			toasts.error(getApiErrorMessage(e, 'Failed to delete the package'));
		}
	}
</script>

{#snippet nameCell(pkg: ModelPackage)}
	<div class="min-w-0">
		<div class="truncate">{pkg.name}</div>
		{#if pkg.description}<div class="truncate text-xs text-fg-subtle">{pkg.description}</div>{/if}
	</div>
{/snippet}

{#snippet rowActions(pkg: ModelPackage)}
	<div class="flex items-center justify-end gap-1" role="presentation" onclick={(e) => e.stopPropagation()}>
		<IconButton icon="edit" label="Edit package" size="sm" onclick={() => openDetail(pkg.id)} />
		<IconButton icon="trash" label="Delete package" size="sm" onclick={() => remove(pkg)} />
	</div>
{/snippet}

<LibraryShell
	title="Model packages"
	persistKey="admin-backends-library"
	heightClass="h-full"
	{sections}
	{section}
	{onSelectSection}
	count={packages.length}
	loadedCount={packages.length}
	total={packages.length}
	{detailOpen}
>
	{#snippet primary()}
		<Button variant="primary" size="sm" icon="plus" onclick={() => openDetail(NEW_PACKAGE_ID)}>New package</Button>
	{/snippet}

	{#if detailOpen}
		{#if packageParam === NEW_PACKAGE_ID}
			{#key NEW_PACKAGE_ID}
				<ModelPackageDetail pkg={null} onSaved={handleSaved} onDeleted={handleDeleted} />
			{/key}
		{:else if loading && !openPackage}
			<div class="flex h-full items-center justify-center"><Spinner size="lg" /></div>
		{:else if openPackage}
			{#key openPackage.id}
				<ModelPackageDetail pkg={openPackage} onSaved={handleSaved} onDeleted={handleDeleted} />
			{/key}
		{:else}
			<div class="flex h-full items-center justify-center">
				<EmptyState title="Package not found" description="This package may have been deleted." icon="download" compact>
					{#snippet actions()}<Button size="sm" variant="secondary" onclick={() => openDetail(null)}>Back to packages</Button>{/snippet}
				</EmptyState>
			</div>
		{/if}
	{:else if loadError && packages.length === 0}
		<LoadErrorState message={loadError} onRetry={loadPackages} retrying={loading} />
	{:else}
		<div class="flex flex-col gap-3 p-4">
			{#if packages.length > 0}
				<p class="text-xs text-fg-subtle">Download time is an estimate at {DOWNLOAD_MBPS_SLOW} Mbps, the slowest machine you allow.</p>
			{/if}
			<DataTable {columns} rows={packages} getRowId={(pkg) => pkg.id} onRowClick={(pkg) => openDetail(pkg.id)} loading={loading && packages.length === 0}>
				{#snippet emptyState()}
					<EmptyState
						compact
						icon="download"
						title="No model packages yet"
						description="A package is a named set of models. Pick packages when you rent a GPU and they download onto it as soon as it starts."
					>
						{#snippet actions()}
							<Button size="sm" variant="secondary" icon="plus" onclick={() => openDetail(NEW_PACKAGE_ID)}>New package</Button>
						{/snippet}
					</EmptyState>
				{/snippet}
			</DataTable>
		</div>
	{/if}
</LibraryShell>
