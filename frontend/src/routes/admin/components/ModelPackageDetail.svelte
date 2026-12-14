<script lang="ts">
	import { onMount, tick } from 'svelte';
	import { beforeNavigate, goto } from '$app/navigation';
	import { page } from '$app/stores';
	import { api } from '$lib/services/api';
	import { refreshModelTypes } from '$lib/stores/modelTypesLoader';
	import { createModelPackage, deleteModelPackage, getModelPackageSummary, updateModelPackage } from '$lib/services/admin-api';
	import type { ModelPackage, ModelPackageItem, PackageSummary } from '$lib/services/admin-api';
	import type { PresetInfo, PresetModeInfo } from '$lib/types/api';
	import { getApiErrorMessage } from '$lib/utils/logger';
	import { modelDisplayName } from '$lib/utils/modelDisplay';
	import { modelTypePresentation } from '$lib/utils/modelPresentation';
	import { depotModelTypes, modelTypesLoaded } from '$lib/stores/modelTypes.svelte';
	import { toasts } from '$lib/stores/toast';
	import { confirmDialog } from '$lib/stores/confirm';
	import { Alert, Badge, Button, IconButton, Input, ModelPickTrigger } from '$lib/components/ui';
	import { DetailBody, DetailHeader, DetailLayout, DetailSection, KVGrid, KVItem } from '$lib/components/detail';
	import PresetPicker from '$lib/components/preset/PresetPicker.svelte';
	import PickerSelect from '$lib/components/preset/PickerSelect.svelte';
	import ModelAssignmentModal from '$lib/components/modals/ModelAssignmentModal.svelte';
	import { adminSectionIcon } from '../adminSections';
	import { statusVariant } from './provisionedComputeView';
	import { writePackageParam } from './backendsUrlState';
	import {
		addPackageItem,
		buildLinkItem,
		buildPackagePayload,
		canAddLink,
		canSavePackage,
		describePackageItem,
		draftFromPackage,
		DOWNLOAD_MBPS_FAST,
		DOWNLOAD_MBPS_SLOW,
		emptyLinkForm,
		emptyPackageDraft,
		isDraftChanged,
		isHttpUrl,
		linkItems,
		modeItems,
		modelItems,
		formatPackageSize,
		gpuClassLabel,
		itemSizesByKey,
		packageDownloadTime,
		packageItemKey,
		packageSummary,
		sectionSizeTotals,
		removePackageItem,
		rentalBackendHref,
		setModelLink,
		setPresetModes,
		type ModelPackageDraft
	} from './modelPackages';

	let {
		pkg,
		onSaved,
		onDeleted
	}: {
		pkg: ModelPackage | null;
		onSaved: (saved: ModelPackage) => void;
		onDeleted: (deleted: ModelPackage) => void;
	} = $props();

	function startingDraft(): ModelPackageDraft {
		return pkg ? draftFromPackage(pkg) : emptyPackageDraft();
	}

	let baseline = $state<ModelPackageDraft>(startingDraft());
	let draft = $state<ModelPackageDraft>(startingDraft());
	let saving = $state(false);
	let saveError = $state<string | null>(null);
	let leaving = false;

	let presets = $state<PresetInfo[]>([]);
	let modeLabels = $state<Record<string, Record<string, string>>>({});
	let modelNames = $state<Record<string, string>>({});
	let modelTypes = $state<Record<string, string>>({});

	let pickPresetId = $state('');
	let pickModes = $state<PresetModeInfo[]>([]);
	let pickModesLoading = $state(false);
	let pickSelected = $state<string[]>([]);
	let pickEditing = $state(false);
	let modelPickerOpen = $state(false);

	let linkOpen = $state(false);
	let linkMore = $state(false);
	let linkForm = $state(emptyLinkForm());

	let summary = $state<PackageSummary | null>(null);
	let summaryItems = $state<ModelPackageItem[]>([]);

	let highlightKey = $state('');
	let highlightTimer: ReturnType<typeof setTimeout> | undefined;
	let listsEl = $state<HTMLElement | null>(null);

	const dirty = $derived(isDraftChanged(draft, baseline));
	const canSave = $derived(dirty && canSavePackage(draft) && !saving);
	const presetNames = $derived(Object.fromEntries(presets.map((preset) => [preset.id, preset.name])));
	const typeOptions = $derived(
		(modelTypesLoaded() ? depotModelTypes() : []).map((id) => ({
			value: id,
			label: modelTypePresentation(id).label,
			description: modelTypePresentation(id).purpose
		}))
	);
	const typeLabels = $derived(Object.fromEntries(typeOptions.map((option) => [option.value, option.label])));
	const labelContext = $derived({ presetNames, modeLabels, modelNames, modelTypes, typeLabels });
	const modes = $derived(modeItems(draft.items));
	const models = $derived(modelItems(draft.items));
	const links = $derived(linkItems(draft.items));
	const itemSizes = $derived(itemSizesByKey(summary ? { items: summaryItems, item_sizes: summary.item_sizes } : null));
	const modeTotals = $derived(sectionSizeTotals(modes, itemSizes));
	const modelTotals = $derived(sectionSizeTotals(models, itemSizes));
	const linkTotals = $derived(sectionSizeTotals(links, itemSizes));
	const gpuClasses = $derived(Object.keys(summary?.by_gpu ?? {}).sort((a, b) => Number(a) - Number(b)));
	const allPicked = $derived(pickModes.length > 0 && pickModes.every((mode) => pickSelected.includes(mode.name)));
	const modeOptions = $derived(pickModes.map((mode) => ({ value: mode.name, label: mode.label || mode.name })));
	const pickSummary = $derived(
		pickSelected.length === 0
			? ''
			: allPicked
				? 'All modes'
				: pickModes
						.filter((mode) => pickSelected.includes(mode.name))
						.map((mode) => mode.label || mode.name)
						.join(', ')
	);
	const linkTypeLabel = $derived(typeLabels[linkForm.modelType] ?? '');
	const linkUrlInvalid = $derived(linkForm.url.trim() !== '' && !isHttpUrl(linkForm.url));

	onMount(() => {
		void loadPresets();
		void resolveLabels(draft.items);
		if (pkg) void loadSummary(pkg.id, pkg.items);
		if (!modelTypesLoaded()) void refreshModelTypes();
		return () => clearTimeout(highlightTimer);
	});

	beforeNavigate((navigation) => {
		if (!dirty || leaving || !navigation.to) return;
		navigation.cancel();
		const target = navigation.to.url;
		void confirmDialog({
			title: 'Discard unsaved changes',
			message: 'Discard unsaved changes to this package?',
			variant: 'warning'
		}).then((discard) => {
			if (!discard) return;
			leaving = true;
			void goto(target, { keepFocus: true, noScroll: true });
		});
	});

	async function loadPresets() {
		try {
			const response = await api.listPresets(true);
			if (response.success && response.data) presets = response.data;
		} catch {
			presets = [];
		}
	}

	async function loadSummary(packageId: string, items: ModelPackageItem[]) {
		try {
			const loaded = await getModelPackageSummary(packageId);
			summary = loaded;
			summaryItems = items.map((item) => ({ ...item }));
		} catch {
			summary = null;
		}
	}

	async function loadModeLabels(presetId: string): Promise<PresetModeInfo[]> {
		const response = await api.getPresetModes(presetId);
		const found = response.success && response.data ? response.data.modes : [];
		modeLabels = {
			...modeLabels,
			[presetId]: Object.fromEntries(found.map((mode) => [mode.name, mode.label || mode.name]))
		};
		return found;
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

	async function flash(key: string) {
		clearTimeout(highlightTimer);
		highlightKey = '';
		await tick();
		highlightKey = key;
		listsEl?.querySelector(`[data-item-key="${CSS.escape(key)}"]`)?.scrollIntoView({ block: 'nearest' });
		highlightTimer = setTimeout(() => (highlightKey = ''), 1800);
	}

	function clearPicker() {
		pickPresetId = '';
		pickModes = [];
		pickSelected = [];
		pickEditing = false;
	}

	async function choosePreset(presetId: string, preselected: string[] = []) {
		pickPresetId = presetId;
		pickSelected = preselected;
		pickModes = [];
		if (!presetId) return;
		pickModesLoading = true;
		try {
			const found = await loadModeLabels(presetId);
			if (pickPresetId === presetId) pickModes = found;
		} catch (e: unknown) {
			saveError = getApiErrorMessage(e, 'Failed to load the preset modes');
		} finally {
			pickModesLoading = false;
		}
	}

	function editModes(item: { preset_id: string; modes: string[] }) {
		pickEditing = true;
		void choosePreset(item.preset_id, [...item.modes]);
	}

	function applyModes() {
		if (!pickPresetId) return;
		const presetId = pickPresetId;
		draft = {
			...draft,
			items: pickEditing
				? setPresetModes(draft.items, presetId, pickSelected)
				: addPackageItem(draft.items, { kind: 'mode', preset_id: presetId, modes: pickSelected })
		};
		clearPicker();
		void flash(`mode:${presetId}`);
	}

	function addModel(model: { id: string; model_type?: string; name?: string | null; filename?: string | null }) {
		modelPickerOpen = false;
		modelNames = { ...modelNames, [model.id]: modelDisplayName(model) };
		if (model.model_type) modelTypes = { ...modelTypes, [model.id]: model.model_type };
		draft = { ...draft, items: addPackageItem(draft.items, { kind: 'model', model_id: model.id }) };
		void flash(`model:${model.id}`);
	}

	function addLink() {
		if (!canAddLink(linkForm)) return;
		const item = buildLinkItem(linkForm);
		draft = { ...draft, items: addPackageItem(draft.items, item) };
		closeLinkForm();
		void flash(packageItemKey(item));
	}

	function closeLinkForm() {
		linkOpen = false;
		linkMore = false;
		linkForm = emptyLinkForm();
	}

	function removeItem(item: ModelPackageItem) {
		draft = { ...draft, items: removePackageItem(draft.items, item) };
	}

	function itemUrlInvalid(url: string | undefined): boolean {
		return !!url && !isHttpUrl(url);
	}

	async function save() {
		if (!canSave) return;
		saving = true;
		saveError = null;
		try {
			const payload = buildPackagePayload(draft);
			const saved = pkg ? await updateModelPackage(pkg.id, payload) : await createModelPackage(payload);
			baseline = draftFromPackage(saved);
			draft = draftFromPackage(saved);
			toasts.success('Package saved');
			onSaved(saved);
			void loadSummary(saved.id, saved.items);
		} catch (e: unknown) {
			saveError = getApiErrorMessage(e, 'Failed to save the package');
		} finally {
			saving = false;
		}
	}

	async function remove() {
		if (!pkg) return;
		const confirmed = await confirmDialog({
			title: 'Delete package',
			message: `Delete "${pkg.name}"? GPUs that already downloaded its models keep them.`,
			variant: 'danger',
			confirmLabel: 'Delete'
		});
		if (!confirmed) return;
		try {
			await deleteModelPackage(pkg.id);
			leaving = true;
			onDeleted(pkg);
		} catch (e: unknown) {
			toasts.error(getApiErrorMessage(e, 'Failed to delete the package'));
		}
	}

	function rowSize(key: string): string {
		const size = itemSizes[key];
		return size ? formatPackageSize(size) : '';
	}

	function back() {
		void goto(writePackageParam($page.url, null), { keepFocus: true, noScroll: true });
	}
</script>

<div class="flex h-full flex-col">
	<DetailHeader
		title={baseline.name || 'New package'}
		icon={adminSectionIcon('backends')}
		backLabel="Model packages"
		onBack={back}
	>
		{#snippet subtitle()}{packageSummary(draft.items)}{#if summary && summary.size_bytes !== null} · {formatPackageSize(summary)}{/if}{/snippet}
		{#snippet actions()}
			{#if !dirty && pkg}
				<span class="text-xs text-fg-subtle">Saved</span>
			{/if}
			{#if pkg}
				<IconButton icon="trash" label="Delete package" size="sm" onclick={remove} />
			{/if}
			<Button variant="primary" size="sm" loading={saving} disabled={!canSave} onclick={save}>
				{pkg ? 'Save' : 'Create package'}
			</Button>
		{/snippet}
	</DetailHeader>

	<DetailBody>
		<DetailLayout>
			{#snippet main()}
				<div bind:this={listsEl} class="space-y-4">
					{#if saveError}
						<Alert variant="danger" density="compact">{saveError}</Alert>
					{/if}

					<DetailSection label="Details" icon="info">
						<div class="space-y-3">
							<div>
								<label for="package-name" class="label">Name</label>
								<Input id="package-name" bind:value={draft.name} placeholder="Starter models" />
							</div>
							<div>
								<label for="package-description" class="label">Description</label>
								<Input id="package-description" bind:value={draft.description} placeholder="Optional" />
							</div>
						</div>
					</DetailSection>

					<DetailSection label="Preset modes" icon="sliders">
							{#snippet headerExtra()}{#if modeTotals}<span class="font-mono text-xs text-fg-subtle tabular-nums">{formatPackageSize(modeTotals)}</span>{/if}{/snippet}
						{#if modes.length === 0}
							<p class="text-xs text-fg-subtle">No presets yet. Each one brings the files its modes need.</p>
						{:else}
							<ul class="divide-y divide-line rounded-lg border border-line">
								{#each modes as item (packageItemKey(item))}
									{@const key = packageItemKey(item)}
									{@const label = describePackageItem(item, labelContext)}
									<li class="flex items-center gap-2 px-3 py-2" class:row-flash={highlightKey === key} data-item-key={key}>
										<span class="min-w-0 flex-1">
											<span class="block truncate text-sm text-fg">{label.title}</span>
											<span class="mt-1 flex flex-wrap gap-1">
												{#each label.detail === 'all modes' ? ['All modes'] : label.detail.split(', ') as chip (chip)}
													<Badge size="sm" variant="neutral">{chip}</Badge>
												{/each}
											</span>
										</span>
										<span class="font-mono text-xs text-fg-subtle tabular-nums">{rowSize(key)}</span>
										<IconButton icon="edit" label="Edit modes" size="xs" onclick={() => editModes(item)} />
										<IconButton icon="close" label="Remove preset" size="xs" onclick={() => removeItem(item)} />
									</li>
								{/each}
							</ul>
						{/if}

						<div class="mt-3 space-y-3 rounded-lg border border-line bg-surface-1 p-3">
							<div>
								<span class="label">{pickEditing ? 'Editing modes' : 'Add a preset'}</span>
								<PresetPicker
									{presets}
									selectedPreset={pickPresetId}
									disabled={pickEditing}
									recordRecent={false}
									on:select={(event) => choosePreset(event.detail)}
								/>
							</div>
							{#if pickPresetId}
								<div>
									<span class="label">Modes</span>
									<PickerSelect
										label="Choose modes"
										placeholder={pickModesLoading ? 'Loading modes' : 'Choose modes'}
										options={modeOptions}
										values={pickSelected}
										onchangeValues={(next) => (pickSelected = next)}
										allLabel="All modes"
										summary={pickSummary}
									/>
								</div>
								<div class="flex items-center justify-end gap-2">
									<Button variant="ghost" size="sm" onclick={clearPicker}>Cancel</Button>
									<Button
										variant="secondary"
										size="sm"
										icon={pickEditing ? 'check' : 'plus'}
										disabled={pickModesLoading || (pickSelected.length === 0 && !pickEditing)}
										onclick={applyModes}
									>
										{pickEditing ? 'Update modes' : 'Add to package'}
									</Button>
								</div>
							{/if}
							<p class="text-xs text-fg-subtle">Modes of one preset share their files, sized for the GPU you rent and downloaded once.</p>
						</div>
					</DetailSection>

					<DetailSection label="Library models" icon="box">
							{#snippet headerExtra()}{#if modelTotals}<span class="font-mono text-xs text-fg-subtle tabular-nums">{formatPackageSize(modelTotals)}</span>{/if}{/snippet}
						{#if models.length === 0}
							<p class="text-xs text-fg-subtle">No library models yet. Add a LoRA, upscaler or any model you own.</p>
						{:else}
							<ul class="divide-y divide-line rounded-lg border border-line">
								{#each models as item (packageItemKey(item))}
									{@const key = packageItemKey(item)}
									{@const label = describePackageItem(item, labelContext)}
									<li class="space-y-1.5 px-3 py-2" class:row-flash={highlightKey === key} data-item-key={key}>
										<div class="flex items-center gap-2">
											<span class="min-w-0 flex-1 truncate text-sm text-fg">
												{label.title}
												<span class="text-fg-subtle">·</span>
												<span class="text-fg-muted">{label.detail}</span>
											</span>
											<span class="font-mono text-xs text-fg-subtle tabular-nums">{rowSize(key)}</span>
											<IconButton icon="close" label="Remove model" size="xs" onclick={() => removeItem(item)} />
										</div>
										<Input
											class="w-full text-xs"
											value={item.url ?? ''}
											invalid={itemUrlInvalid(item.url)}
											placeholder="Download link (optional)"
											aria-label="Download link for {label.title}"
											oninput={(event: Event) =>
												(draft = {
													...draft,
													items: setModelLink(draft.items, item.model_id, (event.currentTarget as HTMLInputElement).value)
												})}
										/>
									</li>
								{/each}
							</ul>
						{/if}

						<div class="mt-3">
							<ModelPickTrigger
								id="package-model"
								value={null}
								placeholder="Add a LoRA, upscaler or other model"
								allowClear={false}
								onopen={() => (modelPickerOpen = true)}
								onclear={() => {}}
							/>
							<p class="mt-1.5 text-xs text-fg-subtle">A download link on a model replaces where the machine gets that file.</p>
						</div>
					</DetailSection>

					<DetailSection label="Download links" icon="download">
							{#snippet headerExtra()}{#if linkTotals}<span class="font-mono text-xs text-fg-subtle tabular-nums">{formatPackageSize(linkTotals)}</span>{/if}{/snippet}
						{#if links.length === 0}
							<p class="text-xs text-fg-subtle">No links yet. Add one for a file that is not in your library.</p>
						{:else}
							<ul class="divide-y divide-line rounded-lg border border-line">
								{#each links as item (packageItemKey(item))}
									{@const key = packageItemKey(item)}
									{@const label = describePackageItem(item, labelContext)}
									<li class="flex items-center gap-2 px-3 py-2" class:row-flash={highlightKey === key} data-item-key={key}>
										<span class="min-w-0 flex-1 truncate text-sm text-fg">
											{label.title}
											<span class="text-fg-subtle">·</span>
											<span class="text-fg-muted">{label.detail}</span>
										</span>
										<span class="font-mono text-xs text-fg-subtle tabular-nums">{rowSize(key)}</span>
										<IconButton icon="close" label="Remove link" size="xs" onclick={() => removeItem(item)} />
									</li>
								{/each}
							</ul>
						{/if}

						<div class="mt-3">
							{#if !linkOpen}
								<Button variant="secondary" size="sm" icon="plus" onclick={() => (linkOpen = true)}>Add download link</Button>
							{:else}
								<div class="space-y-3 rounded-lg border border-line bg-surface-1 p-3">
									<div>
										<label for="package-link-url" class="label">Link</label>
										<Input
											id="package-link-url"
											bind:value={linkForm.url}
											invalid={linkUrlInvalid}
											placeholder="https://"
										/>
										{#if linkUrlInvalid}
											<p class="mt-1 text-xs text-danger">Use a link that starts with http:// or https://</p>
										{/if}
									</div>
									<div>
										<span class="label">Goes into</span>
										<PickerSelect
											label="Choose where the file goes"
											placeholder="Choose a type"
											options={typeOptions}
											value={linkForm.modelType}
											onchange={(next) => (linkForm.modelType = next)}
											summary={linkTypeLabel}
										/>
									</div>
									{#if linkMore}
										<div>
											<label for="package-link-name" class="label">File name</label>
											<Input id="package-link-name" bind:value={linkForm.filename} placeholder="Leave empty to use the link's name" />
										</div>
										<div>
											<label for="package-link-sha" class="label">SHA-256</label>
											<Input id="package-link-sha" bind:value={linkForm.sha256} class="font-mono" placeholder="Optional check of the file" />
										</div>
									{/if}
									<div class="flex items-center justify-between gap-2">
										<Button variant="ghost" size="sm" onclick={() => (linkMore = !linkMore)}>
											{linkMore ? 'Fewer options' : 'More options'}
										</Button>
										<div class="flex items-center gap-2">
											<Button variant="ghost" size="sm" onclick={closeLinkForm}>Cancel</Button>
											<Button variant="secondary" size="sm" icon="plus" disabled={!canAddLink(linkForm)} onclick={addLink}>
												Add to package
											</Button>
										</div>
									</div>
								</div>
							{/if}
							<p class="mt-1.5 text-xs text-fg-subtle">The machine downloads this file. CivitAI and Hugging Face links use your provider keys.</p>
						</div>
					</DetailSection>
				</div>
			{/snippet}
			{#snippet aside()}
				{#if summary}
					<DetailSection label="Download">
						<div class="space-y-3">
							<div>
								<div class="font-mono text-xl font-semibold tabular-nums text-fg">{formatPackageSize(summary)}</div>
								<div class="text-xs text-fg-subtle">in {summary.files} {summary.files === 1 ? 'file' : 'files'}</div>
							</div>
							<KVGrid>
								<KVItem label="At {DOWNLOAD_MBPS_SLOW} Mbps" mono>{packageDownloadTime(summary, DOWNLOAD_MBPS_SLOW) || '—'}</KVItem>
								<KVItem label="At 1 Gbps" mono>{packageDownloadTime(summary, DOWNLOAD_MBPS_FAST) || '—'}</KVItem>
								{#each gpuClasses as vram (vram)}
									<KVItem label={gpuClassLabel(vram)} mono>{formatPackageSize(summary.by_gpu[vram])}</KVItem>
								{/each}
							</KVGrid>
							<p class="text-xs text-fg-subtle">
								Estimates from the file sizes, not measured speeds. Preset files change with the GPU you rent: smaller GPUs get lighter weights.
							</p>
						</div>
					</DetailSection>
					<DetailSection label="Used by">
						{#if summary.used_by.length === 0}
							<p class="text-xs text-fg-subtle">No rented GPU uses this package yet.</p>
						{:else}
							<ul class="space-y-2">
								{#each summary.used_by as rental (rental.id)}
									<li class="flex items-center justify-between gap-2">
										{#if rental.backend_id}
											<a class="min-w-0 truncate text-sm text-signal hover:underline" href={rentalBackendHref($page.url.pathname, rental.backend_id)}>
												{rental.backend_id}
											</a>
										{:else}
											<span class="min-w-0 truncate text-sm text-fg-muted">{rental.profile_name}</span>
										{/if}
										<Badge variant={statusVariant(rental.status)} size="sm" dot class="uppercase">{rental.status}</Badge>
									</li>
								{/each}
							</ul>
						{/if}
					</DetailSection>
				{/if}
			{/snippet}
		</DetailLayout>
	</DetailBody>
</div>

{#if modelPickerOpen}
	<ModelAssignmentModal
		selectionMode="single"
		title="Add a model"
		subtitle="Search the model library or narrow it by type, then select one model."
		onSelect={addModel}
		onClose={() => (modelPickerOpen = false)}
	/>
{/if}

<style>
	.row-flash {
		animation: row-flash 1.8s ease-out;
	}

	@keyframes row-flash {
		from {
			background-color: rgb(var(--signal) / 0.2);
		}
		to {
			background-color: transparent;
		}
	}

	@media (prefers-reduced-motion: reduce) {
		.row-flash {
			animation: none;
			background-color: rgb(var(--signal) / 0.12);
		}
	}
</style>
