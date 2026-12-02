<script>
	import { onMount, untrack } from 'svelte';
	import List from './components/List.svelte';
	import Board from './components/Board.svelte';
	import Animatic from './components/Animatic.svelte';
	import Spin from './components/Spin.svelte';
	import HostUi from '../../../../sdk/HostUi.svelte';
	import Compare from './review/Compare.svelte';
	import BlockFocus from './review/BlockFocus.svelte';
	import ClipDetail from './review/ClipDetail.svelte';
	import { store, configureStore, openStoryline, closeStoryline, loadList, disposeStore, refresh } from './store.svelte.ts';
	import { createSocketFactory } from './socket.ts';
	import { applyPatch, buildQuery, parseRoute, viewOf } from './nav.ts';
	import { registerIcons, confirmAction, toast } from './host.ts';
	import { watchViewport } from './viewport.svelte.ts';
	import FramesFlow from './components/FramesFlow.svelte';
	import { requestFrames } from './ui.svelte.ts';

	let { api, route: routeName = 'storyline', navigate, replaceUrl, setHeaderHidden } = $props();

	let route = $state(parseRoute(typeof window === 'undefined' ? '' : window.location.search));

	const view = $derived(viewOf(route));
	const base = $derived(`/plugins/${routeName}`);
	const host = $derived({ api, confirm: confirmAction, toast, hostComponents: typeof window === 'undefined' ? {} : window.__potionui?.components });

	function go(patch) {
		if (patch && ('add_frame' in patch || 'picker' in patch)) {
			const id = patch.add_frame ?? (patch.picker === 'frame' ? (patch.block ?? route.block) : null);
			if (id) requestFrames(id);
			return;
		}
		const next = applyPatch(route, patch ?? {});
		route = next;
		const path = `${base}${buildQuery(next)}`;
		if (typeof navigate === 'function') navigate(path);
		else if (typeof replaceUrl === 'function') replaceUrl(path);
	}

	const toList = () => go({ storyline: null });
	const toBoard = () => go({ block: null, frame: null, clip: null, compare: null, animatic: null });

	onMount(() => {
		setHeaderHidden?.(true);
		registerIcons();
		configureStore(api, createSocketFactory(api), () => {
			toast('info', 'This storyline was deleted');
			go({ storyline: null });
		});
		const stopViewport = watchViewport();
		const popstate = () => (route = parseRoute(window.location.search));
		window.addEventListener('popstate', popstate);
		return () => {
			window.removeEventListener('popstate', popstate);
			stopViewport();
			disposeStore();
			setHeaderHidden?.(false);
		};
	});

	$effect(() => {
		const id = route.storyline;
		untrack(() => {
			if (id) openStoryline(id);
			else {
				closeStoryline();
				loadList();
			}
		});
	});

	const ready = $derived(store.storyline && store.storyline.id === route.storyline);
</script>

<div class="h-full min-h-0 w-full bg-canvas text-fg" style="height: 100%">
	{#if view === 'list'}
		<List storylines={store.storylines} loading={store.listLoading} error={store.listError} onopen={(id) => go({ storyline: id })} onreload={loadList} {navigate} />
	{:else if !ready}
		<div class="flex h-full flex-col items-center justify-center gap-3 p-6 text-center text-fg-muted">
			{#if store.error}
				<p class="text-base text-danger">{store.error}</p>
				<div class="flex gap-2">
					<HostUi name="Button" props={{ variant: 'secondary', onclick: refresh }}>Try again</HostUi>
					<HostUi name="Button" props={{ variant: 'ghost', onclick: toList }}>Back to storylines</HostUi>
				</div>
			{:else}
				<Spin size={20} />
			{/if}
		</div>
	{:else if view === 'animatic'}
		<Animatic storyline={store.storyline} back={toBoard} />
	{:else if view === 'block' && route.compare}
		<Compare storyline={store.storyline} blockId={route.block} frameId={route.frame} revA={route.compare[0]} revB={route.compare[1]} {go} back={() => go({ compare: null })} {host} />
	{:else if view === 'block'}
		<BlockFocus storyline={store.storyline} blockId={route.block} frameId={route.frame} compare={route.compare} {go} back={toBoard} {host} />
	{:else if view === 'clip'}
		<ClipDetail storyline={store.storyline} clipId={route.clip} {go} back={toBoard} {host} />
	{:else}
		<Board storyline={store.storyline} {go} {host} back={toList} />
	{/if}
	{#if ready}
		<FramesFlow storyline={store.storyline} />
	{/if}
</div>
