<script>
	import { untrack } from 'svelte';
	import { hostComponents } from './host.ts';
	let { name, props = {} } = $props();
	let el = $state();
	let entry = null;
	let handle = null;
	$effect(() => {
		if (!el)
			return;
		const found = hostComponents()?.[name];
		if (!found)
			return;
		entry = found;
		handle = found.mount(el, untrack(() => props));
		return () => {
			found.unmount(handle);
			handle = null;
			entry = null;
		};
	});
	$effect(() => {
		const next = props;
		if (entry && handle)
			entry.update(handle, next);
	});
</script>

<span bind:this={el} style="display:contents"></span>
