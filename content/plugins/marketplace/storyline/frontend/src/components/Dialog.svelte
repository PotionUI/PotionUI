<script>
	import { onMount } from 'svelte';
	import { overlayLayer, suppressShortcuts } from '../host.ts';
	import Glyph from './Glyph.svelte';

	let { title, onclose, width = 440, children, footer, ariaLabel } = $props();

	let panel = $state();

	onMount(() => {
		const release = suppressShortcuts();
		const previous = document.activeElement;
		const focusable = panel?.querySelector('input, textarea, button:not([data-close])');
		focusable?.focus();
		return () => {
			release();
			if (previous && typeof previous.focus === 'function') previous.focus();
		};
	});

	function keydown(event) {
		if (event.key === 'Escape') {
			event.stopPropagation();
			onclose?.();
			return;
		}
		if (event.key !== 'Tab' || !panel) return;
		const nodes = [...panel.querySelectorAll('a[href], button:not([disabled]), input:not([disabled]), textarea:not([disabled]), select:not([disabled]), [tabindex]:not([tabindex="-1"])')];
		if (!nodes.length) return;
		const first = nodes[0];
		const last = nodes[nodes.length - 1];
		if (event.shiftKey && document.activeElement === first) {
			event.preventDefault();
			last.focus();
		} else if (!event.shiftKey && document.activeElement === last) {
			event.preventDefault();
			first.focus();
		}
	}
</script>

<div class="fixed inset-0 flex items-center justify-center bg-scrim/60 p-4" use:overlayLayer onkeydown={keydown} role="presentation" onpointerdown={(e) => e.target === e.currentTarget && onclose?.()}>
	<div bind:this={panel} class="flex max-h-[90vh] w-full flex-col rounded-xl border border-line-strong bg-surface-1 shadow-overlay" style="max-width: {width}px" role="dialog" aria-modal="true" aria-label={ariaLabel ?? title}>
		<div class="flex items-center justify-between gap-3 px-5 pt-4 pb-3">
			<h2 class="text-lg font-semibold text-fg">{title}</h2>
			<button type="button" data-close class="rounded p-1 text-fg-muted hover:bg-surface-3 hover:text-fg" aria-label="Close" onclick={() => onclose?.()}>
				<Glyph name="x" />
			</button>
		</div>
		<div class="min-h-0 flex-1 overflow-y-auto px-5 pb-4">{@render children?.()}</div>
		{#if footer}
			<div class="flex items-center justify-end gap-2 border-t border-line px-5 py-3">{@render footer()}</div>
		{/if}
	</div>
</div>
