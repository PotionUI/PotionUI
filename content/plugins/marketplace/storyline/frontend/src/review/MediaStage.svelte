<script>
	import PendingState from './PendingState.svelte';
	let { revision, media = $bindable(null), children } = $props();
	let natural = $state(null);
	$effect(() => {
		media = revision?.width && revision?.height ? { w: revision.width, h: revision.height } : natural;
	});
	$effect(() => {
		revision?.id;
		natural = null;
	});
	function loaded(event) {
		const img = event.currentTarget;
		if (img.naturalWidth > 0)
			natural = { w: img.naturalWidth, h: img.naturalHeight };
	}
	function videoLoaded(event) {
		const video = event.currentTarget;
		if (video.videoWidth > 0)
			natural = { w: video.videoWidth, h: video.videoHeight };
	}
</script>

<div class="relative h-full w-full overflow-hidden bg-black" data-media-stage>
	{#if revision && revision.state === 'ready' && revision.url && revision.media_type === 'video'}
		<video class="absolute inset-0 h-full w-full bg-black object-contain" src={revision.url} poster={revision.thumbnail_url ?? undefined} controls loop muted autoplay playsinline onloadedmetadata={videoLoaded}></video>
	{:else if revision && revision.state === 'ready' && revision.url}
		<img class="absolute inset-0 h-full w-full select-none object-contain" src={revision.url} alt="" draggable="false" onload={loaded} />
	{:else if revision}
		<PendingState {revision} />
	{/if}
	{@render children?.()}
</div>
