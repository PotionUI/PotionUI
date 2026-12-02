<script lang="ts">
	import { onMount } from 'svelte';
	import { api } from '$lib/services/api';
	import {
		createModelPackage,
		deleteModelPackage,
		listModelPackages,
		updateModelPackage
	} from '$lib/services/admin-api';
	import type { ModelPackage, ModelPackageItem } from '$lib/services/admin-api';
	import type { PresetInfo, PresetModeInfo } from '$lib/types/api';
	import { getApiErrorMessage } from '$lib/utils/logger';
	import { modelDisplayName } from '$lib/utils/modelDisplay';
	import { timeAgo } from '$lib/utils/relativeTime';
	import { toasts } from '$lib/stores/toast';
	import { confirmDialog } from '$lib/stores/confirm';
	import { Alert, Button, EmptyState, IconButton, Input, LoadErrorState, ModelPickTrigger } from '$lib/components/ui';
	import ConfirmDialog from '$lib/components/modals/ConfirmDialog.svelte';
	import ModelAssignmentModal from '$lib/components/modals/ModelAssignmentModal.svelte';
	import LibraryShell from '$lib/components/library/LibraryShell.svelte';
	import { DataTable, type DataTableColumn } from '$lib/components/table';
	import type { LibrarySectionMeta } from '$lib/components/library/librarySection';
	import type { BackendLibrarySection } from './backends/backendsLibrarySections';
	import {
		addPackageItem,
		buildPackagePayload,
		canSavePackage,
		describePackageItem,
		draftFromPackage,
		emptyPackageDraft,
		packageItemCountLabel,
		packageItemKey,
		removePackageItem,
		type ModelPackageDraft
	} from './modelPackages';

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

	let presets = $state<PresetInfo[]>([]);
	let modeLabels = $state<Record<string, Record<string, string>>>({});
	let modelNames = $state<Record<string, string>>({});
	let modelTypes = $state<Record<string, string>>({});

	let editorOpen = $state(false);
	let editingId = $state<string | null>(null);
	let draft = $state<ModelPackageDraft>(emptyPackageDraft());
	let saving = $state(false);
	let saveError = $state<string | null>(null);

	let pickPresetId = $state('');
	let pickModes = $state<PresetModeInfo[]>([]);
	let pickModesLoading = $state(false);
	let pickMode = $state('');
	let modelPickerOpen = $state(false);

	const presetNames = $derived(Object.fromEntries(presets.map((preset) => [preset.id, preset.name])));
	const labelContext = $derived({ presetNames, modeLabels, modelNames, modelTypes });
	const canSave = $derived(canSavePackage(draft) && !saving);

	const columns: DataTableColumn<ModelPackage>[] = [
		{ key: 'name', label: 'Name', width: 'minmax(140px,2fr)', cell: nameCell },
		{ key: 'items', label: 'Items', width: '90px', mono: true, accessor: (pkg) => packageItemCountLabel(pkg.items.length) },
		{ key: 'updated', label: 'Updated', width: '110px', priority: 1, accessor: (pkg) => (pkg.updated_at ? timeAgo(pkg.updated_at) : '') },
		{ key: 'actions', label: '', width: '84px', align: 'right', cell: rowActions }
	];

	onMount(() => {
		void loadPackages();
		void loadPresets();
	});

	async function loadPackages() {
		loading = true;
		loadError = null;
		try {
			packages = await listModelPackages();
			void resolveLabels(packages.flatMap((pkg) => pkg.items));
		} catch (e: unknown) {
			loadError = getApiErrorMessage(e, 'Failed to load model packages');
		} finally {
			loading = false;
		}
	}

	async function loadPresets() {
		try {
			const response = await api.listPresets(true);
			if (response.success && response.data) presets = response.data;
		} catch {
			presets = [];
		}
	}

	async function loadModeLabels(presetId: string): Promise<PresetModeInfo[]> {
		const response = await api.getPresetModes(presetId);
		const modes = response.success && response.data ? response.data.modes : [];
		modeLabels = {
			...modeLabels,
			[presetId]: Object.fromEntries(modes.map((mode) => [mode.name, mode.label || mode.name]))
		};
		return modes;
	}

	async function loadModel(modelId: string) {
		try {
			const response = await api.getModelById(modelId);
			const model = response.data?.model;
			if (!model) return;
			modelNames = { ...modelNames, [modelId]: modelDisplayName(model) };
			if (model.model_type) modelTypes = { ...modelTypes, [modelId]: model.model_type };
		} catch {
			return;
		}
	}

	async function resolveLabels(items: ModelPackageItem[]) {
		const presetIds = new Set<string>();
		const modelIds = new Set<string>();
		for (const item of items) {
			if (item.kind === 'mode' && !modeLabels[item.preset_id]) presetIds.add(item.preset_id);
			if (item.kind === 'model' && !modelNames[item.model_id]) modelIds.add(item.model_id);
		}
		await Promise.all([
			...[...presetIds].map((id) => loadModeLabels(id).catch(() => [])),
			...[...modelIds].map(loadModel)
		]);
	}

	function openCreate() {
		editingId = null;
		draft = emptyPackageDraft();
		resetPickers();
		saveError = null;
		editorOpen = true;
	}

	function openEdit(pkg: ModelPackage) {
		editingId = pkg.id;
		draft = draftFromPackage(pkg);
		resetPickers();
		saveError = null;
		editorOpen = true;
	}

	function closeEditor() {
		editorOpen = false;
		modelPickerOpen = false;
	}

	function resetPickers() {
		pickPresetId = '';
		pickModes = [];
		pickMode = '';
		modelPickerOpen = false;
	}

	async function choosePreset(presetId: string) {
		pickPresetId = presetId;
		pickMode = '';
		pickModes = [];
		if (!presetId) return;
		pickModesLoading = true;
		try {
			const modes = await loadModeLabels(presetId);
			if (pickPresetId === presetId) {
				pickModes = modes;
				pickMode = modes[0]?.name ?? '';
			}
		} catch (e: unknown) {
			saveError = getApiErrorMessage(e, 'Failed to load the preset modes');
		} finally {
			pickModesLoading = false;
		}
	}

	function addMode() {
		if (!pickPresetId || !pickMode) return;
		draft = { ...draft, items: addPackageItem(draft.items, { kind: 'mode', preset_id: pickPresetId, mode: pickMode }) };
		pickPresetId = '';
		pickModes = [];
		pickMode = '';
	}

	function addModel(model: { id: string; model_type?: string; name?: string | null; filename?: string | null }) {
		modelPickerOpen = false;
		modelNames = { ...modelNames, [model.id]: modelDisplayName(model) };
		if (model.model_type) modelTypes = { ...modelTypes, [model.id]: model.model_type };
		draft = { ...draft, items: addPackageItem(draft.items, { kind: 'model', model_id: model.id }) };
	}

	function removeItem(item: ModelPackageItem) {
		draft = { ...draft, items: removePackageItem(draft.items, item) };
	}

	async function save() {
		if (!canSave) return;
		saving = true;
		saveError = null;
		try {
			const payload = buildPackagePayload(draft);
			if (editingId) await updateModelPackage(editingId, payload);
			else await createModelPackage(payload);
			closeEditor();
			await loadPackages();
		} catch (e: unknown) {
			saveError = getApiErrorMessage(e, 'Failed to save the package');
		} finally {
			saving = false;
		}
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
		<IconButton icon="edit" label="Edit package" size="sm" onclick={() => openEdit(pkg)} />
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
>
	{#snippet primary()}
		<Button variant="primary" size="sm" icon="plus" onclick={openCreate}>New package</Button>
	{/snippet}

	{#if loadError && packages.length === 0}
		<LoadErrorState message={loadError} onRetry={loadPackages} retrying={loading} />
	{:else}
		<div class="flex flex-col gap-3 p-4">
			<DataTable {columns} rows={packages} getRowId={(pkg) => pkg.id} onRowClick={openEdit} loading={loading && packages.length === 0}>
				{#snippet emptyState()}
					<EmptyState
						compact
						icon="download"
						title="No model packages yet"
						description="A package is a named set of models. Pick packages when you rent a GPU and they download onto it as soon as it starts."
					>
						{#snippet actions()}
							<Button size="sm" variant="secondary" icon="plus" onclick={openCreate}>New package</Button>
						{/snippet}
					</EmptyState>
				{/snippet}
			</DataTable>
		</div>
	{/if}
</LibraryShell>

<ConfirmDialog
	isOpen={editorOpen}
	title={editingId ? 'Edit package' : 'New package'}
	sizeClass="md:max-w-xl md:w-full"
	busy={saving}
	confirmLabel={editingId ? 'Save' : 'Create package'}
	confirmDisabled={!canSave}
	onConfirm={save}
	onCancel={closeEditor}
>
	<div class="space-y-4 px-6 py-4">
		{#if saveError}
			<Alert variant="danger" density="compact">{saveError}</Alert>
		{/if}

		<div>
			<label for="package-name" class="label">Name</label>
			<Input id="package-name" bind:value={draft.name} placeholder="Starter models" />
		</div>

		<div>
			<label for="package-description" class="label">Description</label>
			<Input id="package-description" bind:value={draft.description} placeholder="Optional" />
		</div>

		<div>
			<span class="label">Items</span>
			{#if draft.items.length === 0}
				<p class="text-sm text-fg-muted">Nothing added yet.</p>
			{:else}
				<ul class="divide-y divide-line rounded-lg border border-line">
					{#each draft.items as item (packageItemKey(item))}
						{@const label = describePackageItem(item, labelContext)}
						<li class="flex items-center gap-2 px-3 py-1.5">
							<span class="min-w-0 flex-1 truncate text-sm text-fg">{label.title}</span>
							<span class="font-mono text-xs uppercase tracking-[0.06em] text-fg-subtle">{label.detail}</span>
							<IconButton icon="close" label="Remove item" size="xs" onclick={() => removeItem(item)} />
						</li>
					{/each}
				</ul>
			{/if}
		</div>

		<div class="space-y-3 rounded-lg border border-line bg-surface-1 p-3">
			<div class="grid grid-cols-1 gap-2 sm:grid-cols-[1fr_1fr_auto] sm:items-end">
				<div>
					<label for="package-preset" class="label">Preset</label>
					<select
						id="package-preset"
						class="input"
						value={pickPresetId}
						onchange={(e) => choosePreset((e.target as HTMLSelectElement).value)}
					>
						<option value="">Choose a preset</option>
						{#each presets as preset (preset.id)}
							<option value={preset.id}>{preset.name}</option>
						{/each}
					</select>
				</div>
				<div>
					<label for="package-mode" class="label">Mode</label>
					<select
						id="package-mode"
						class="input"
						bind:value={pickMode}
						disabled={!pickPresetId || pickModesLoading || pickModes.length === 0}
					>
						{#each pickModes as mode (mode.name)}
							<option value={mode.name}>{mode.label || mode.name}</option>
						{/each}
					</select>
				</div>
				<Button variant="secondary" size="sm" icon="plus" disabled={!pickPresetId || !pickMode} onclick={addMode}>Add mode</Button>
			</div>
			<p class="text-xs text-fg-subtle">A mode brings its model, VAE and text encoder, sized for the GPU you rent.</p>
			<div>
				<label for="package-model" class="label">Library model</label>
				<ModelPickTrigger
					id="package-model"
					value={null}
					placeholder="Add a LoRA, upscaler or other model"
					allowClear={false}
					onopen={() => (modelPickerOpen = true)}
					onclear={() => {}}
				/>
			</div>
		</div>
	</div>
</ConfirmDialog>

{#if modelPickerOpen}
	<ModelAssignmentModal
		selectionMode="single"
		title="Add a model"
		subtitle="Search the model library or narrow it by type, then select one model."
		onSelect={addModel}
		onClose={() => (modelPickerOpen = false)}
	/>
{/if}
