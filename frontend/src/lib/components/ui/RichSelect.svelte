<script lang="ts">
	import Icon from '../Icon.svelte';
	import Badge from './Badge.svelte';
	import dismiss from '$lib/actions/dismiss';
	import portal from '$lib/actions/portal';
	import overlayLayer from '$lib/actions/overlayLayer';
	import { computeFlippedMenuPosition, type FlippedMenuPosition } from '$lib/utils/menuPosition';

	type Tone = 'neutral' | 'success' | 'warning' | 'danger' | 'info' | 'signal';

	export interface RichSelectOption {
		value: string;
		label: string;
		detail?: string | null;
		badges?: { label: string; tone?: string }[];
	}

	let {
		id,
		options,
		value = '',
		disabled = false,
		placeholder = 'Select…',
		emptyLabel = 'No options available',
		label,
		onchange
	}: {
		id: string;
		options: RichSelectOption[];
		value?: string;
		disabled?: boolean;
		placeholder?: string;
		emptyLabel?: string;
		label?: string;
		onchange: (value: string) => void;
	} = $props();

	const tones: Tone[] = ['neutral', 'success', 'warning', 'danger', 'info', 'signal'];
	const listboxId = $derived(`${id}-listbox`);

	let open = $state(false);
	let activeIndex = $state(0);
	let position = $state<FlippedMenuPosition | null>(null);
	let listWidth = $state(320);
	let wrapper = $state<HTMLDivElement | null>(null);

	const selected = $derived(options.find((o) => o.value === value) ?? null);
	const isEmpty = $derived(options.length === 0);
	const inactive = $derived(disabled || isEmpty);

	function tone(raw: string | undefined): Tone {
		return tones.includes(raw as Tone) ? (raw as Tone) : 'neutral';
	}

	function reposition() {
		if (!wrapper) return;
		listWidth = Math.max(wrapper.getBoundingClientRect().width, 240);
		position = computeFlippedMenuPosition(wrapper, { width: listWidth, heightEstimate: 320, gap: 4 });
	}

	function openList() {
		if (open || inactive) return;
		const current = options.findIndex((o) => o.value === value);
		activeIndex = current >= 0 ? current : 0;
		reposition();
		open = true;
		scrollActiveIntoView();
	}

	function closeList() {
		open = false;
	}

	function pick(index: number) {
		const option = options[index];
		if (!option) return;
		closeList();
		if (option.value !== value) onchange(option.value);
	}

	function scrollActiveIntoView() {
		queueMicrotask(() => {
			document.getElementById(`${id}-option-${activeIndex}`)?.scrollIntoView?.({ block: 'nearest' });
		});
	}

	function move(delta: number) {
		activeIndex = (activeIndex + delta + options.length) % options.length;
		scrollActiveIntoView();
	}

	function handleKeydown(event: KeyboardEvent) {
		if (inactive) return;
		const key = event.key;
		if (key === 'ArrowDown' || key === 'ArrowUp') {
			event.preventDefault();
			if (!open) openList();
			else move(key === 'ArrowDown' ? 1 : -1);
		} else if (key === 'Home' && open) {
			event.preventDefault();
			activeIndex = 0;
			scrollActiveIntoView();
		} else if (key === 'End' && open) {
			event.preventDefault();
			activeIndex = options.length - 1;
			scrollActiveIntoView();
		} else if (key === 'Enter' || key === ' ') {
			event.preventDefault();
			if (open) pick(activeIndex);
			else openList();
		} else if (key === 'Escape') {
			if (!open) return;
			event.preventDefault();
			event.stopPropagation();
			closeList();
		} else if (key === 'Tab') {
			closeList();
		}
	}

	function handleViewportChange() {
		if (open) reposition();
	}

	const verticalStyle = $derived(
		position ? (position.top !== undefined ? `top: ${position.top}px;` : `bottom: ${position.bottom}px;`) : ''
	);
</script>

<svelte:window onresize={handleViewportChange} onscrollcapture={handleViewportChange} />

<div bind:this={wrapper} class="w-full">
	<button
		{id}
		type="button"
		role="combobox"
		class="input flex w-full items-center gap-2 text-left disabled:opacity-50"
		aria-haspopup="listbox"
		aria-expanded={open}
		aria-controls={listboxId}
		aria-label={label}
		aria-activedescendant={open && options[activeIndex] ? `${id}-option-${activeIndex}` : undefined}
		disabled={inactive}
		onclick={() => (open ? closeList() : openList())}
		onkeydown={handleKeydown}
	>
		<span class="flex min-w-0 flex-1 flex-wrap items-center gap-x-2 gap-y-1">
			{#if selected}
				<span class="min-w-0 truncate text-fg">{selected.label}</span>
				{#each selected.badges ?? [] as badge, i (i)}
					<Badge size="sm" variant={tone(badge.tone)}><span class="font-mono tabular-nums">{badge.label}</span></Badge>
				{/each}
			{:else}
				<span class="truncate text-fg-subtle">{isEmpty ? emptyLabel : placeholder}</span>
			{/if}
		</span>
		<Icon name="chevron-down" className="h-3 w-3 flex-shrink-0 text-fg-subtle" />
	</button>
</div>

{#if open && position}
	<div
		use:dismiss={{ onDismiss: closeList, ignore: [wrapper], escape: false }}
		id={listboxId}
		role="listbox"
		aria-label={label}
		use:portal
		use:overlayLayer
		class="fixed z-overlay overflow-y-auto rounded-xl border border-line bg-surface-1 p-1 shadow-floating"
		style="left: {position.left}px; {verticalStyle} width: min({listWidth}px, calc(100vw - 2rem)); max-height: {Math.min(position.maxHeight, 320)}px;"
	>
		{#each options as option, index (option.value)}
			<div
				id="{id}-option-{index}"
				role="option"
				tabindex="-1"
				aria-selected={option.value === value}
				class="flex cursor-pointer items-start gap-3 rounded px-3 py-2 text-sm {index === activeIndex ? 'bg-surface-2' : ''}"
				onpointerdown={(event) => event.preventDefault()}
				onpointerenter={() => (activeIndex = index)}
				onclick={() => pick(index)}
				onkeydown={(event) => event.key === 'Enter' && pick(index)}
			>
				<span class="flex min-w-0 flex-1 flex-col gap-0.5">
					<span class="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-1">
						<span class="min-w-0 truncate {option.value === value ? 'text-signal font-semibold' : 'text-fg'}">{option.label}</span>
						{#each option.badges ?? [] as badge, i (i)}
							<Badge size="sm" variant={tone(badge.tone)}><span class="font-mono tabular-nums">{badge.label}</span></Badge>
						{/each}
					</span>
					{#if option.detail}
						<span class="text-xs text-fg-muted">{option.detail}</span>
					{/if}
				</span>
				{#if option.value === value}
					<Icon name="check" className="mt-0.5 h-3.5 w-3.5 flex-shrink-0 text-signal" />
				{/if}
			</div>
		{/each}
	</div>
{/if}
