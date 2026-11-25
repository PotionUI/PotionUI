<script lang="ts">
	import tooltip from '$lib/actions/tooltip';
	import portal from '$lib/actions/portal';
	import dismiss from '$lib/actions/dismiss';
	import overlayLayer from '$lib/actions/overlayLayer';
	import Icon from '$lib/components/Icon.svelte';
	import { IconButton } from '$lib/components/ui';
	import type { GenerationReference } from '$lib/types/generation';
	import DetailsSection from './DetailsSection.svelte';
	import { groupReferences, referenceCaption, referenceThumbUrl } from './referencesModel';

	let { references }: { references: GenerationReference[] } = $props();

	let groups = $derived(groupReferences(references));
	let opened: GenerationReference | null = $state(null);
	let failed: Record<string, boolean> = $state({});

	function open(reference: GenerationReference) {
		opened = reference;
	}

	function close() {
		opened = null;
	}

	function broken(reference: GenerationReference): boolean {
		return !reference.available || failed[reference.url] === true;
	}
</script>

{#if groups.length > 0}
	<DetailsSection id="references" title="References" icon="image" count={references.length}>
		<div class="grid gap-3 px-3" data-references>
			{#each groups as group (group.field)}
				<div data-reference-group={group.field}>
					<div class="mb-1.5 flex items-center gap-2">
						<span class="text-sm font-medium text-fg-muted [overflow-wrap:anywhere]">{group.label}</span>
						<span class="font-mono text-sm tabular-nums text-fg-subtle">{group.items.length}</span>
					</div>
					<div class="flex flex-wrap items-start gap-2">
						{#each group.items as reference, index (`${reference.url}-${index}`)}
							{#if broken(reference)}
								<div
									class="flex h-28 w-28 flex-col items-center justify-center gap-1 rounded border border-dashed border-line bg-surface-1 px-2 text-center text-sm text-fg-subtle"
									data-reference-missing
									use:tooltip={reference.name}
								>
									<Icon name={reference.kind} className="h-4 w-4" />
									<span>No longer available</span>
								</div>
							{:else if reference.kind === 'audio'}
								<div class="flex w-full min-w-0 flex-col gap-1 rounded border border-line bg-surface-1 p-2" data-reference-audio>
									<span class="truncate text-sm text-fg" use:tooltip={reference.name}>{referenceCaption(reference)}</span>
									<audio class="h-8 w-full" controls preload="none" src={reference.url}></audio>
								</div>
							{:else}
								<button
									type="button"
									class="group relative block h-28 flex-shrink-0 overflow-hidden rounded border border-line bg-surface-1 hover:border-line-hover"
									aria-label="Open {referenceCaption(reference)}"
									onclick={() => open(reference)}
									use:tooltip={referenceCaption(reference)}
									data-reference-item
								>
									{#if reference.kind === 'video'}
										<video
											class="h-full w-auto max-w-full"
											src={`${reference.url}#t=0.1`}
											preload="metadata"
											muted
											playsinline
											onerror={() => (failed[reference.url] = true)}
										></video>
										<span class="absolute bottom-1 left-1 flex items-center rounded bg-canvas/80 p-0.5 text-fg">
											<Icon name="video" className="h-3.5 w-3.5" />
										</span>
									{:else}
										<img
											class="h-full w-auto max-w-full"
											src={referenceThumbUrl(reference)}
											alt={referenceCaption(reference)}
											loading="lazy"
											onerror={() => (failed[reference.url] = true)}
										/>
									{/if}
								</button>
							{/if}
						{/each}
					</div>
				</div>
			{/each}
		</div>
	</DetailsSection>
{/if}

{#if opened}
	<!-- svelte-ignore a11y_click_events_have_key_events, a11y_no_noninteractive_element_interactions -->
	<div
		use:portal
		use:overlayLayer
		use:dismiss={{ onDismiss: close, outside: false }}
		class="fixed inset-0 flex items-center justify-center bg-canvas/90 p-4"
		style="z-index: var(--z-overlay)"
		role="dialog"
		aria-modal="true"
		aria-label={referenceCaption(opened)}
		tabindex="-1"
		onclick={close}
		data-reference-viewer
	>
		<div class="absolute right-3 top-3">
			<IconButton icon="close" label="Close" variant="overlay" onclick={close} />
		</div>
		{#if opened.kind === 'video'}
			<!-- svelte-ignore a11y_media_has_caption -->
			<video class="max-h-full max-w-full rounded-xl" src={opened.url} controls autoplay onclick={(e) => e.stopPropagation()}></video>
		{:else}
			<img class="max-h-full max-w-full rounded-xl object-contain" src={opened.url} alt={referenceCaption(opened)} onclick={(e) => e.stopPropagation()} />
		{/if}
	</div>
{/if}
