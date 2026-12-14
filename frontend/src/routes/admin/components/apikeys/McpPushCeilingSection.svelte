<script lang="ts">
	import { onMount } from 'svelte';
	import { DetailSection } from '$lib/components/detail';
	import { Switch } from '$lib/components/ui';
	import { api } from '$lib/services/api/index';
	import { parseApiError } from '$lib/utils/apiErrors';
	import { toasts } from '$lib/stores/toast';

	let allowed = $state<boolean | null>(null);
	let failed = $state(false);
	let busy = $state(false);
	let version = $state(0);

	async function load() {
		failed = false;
		try {
			allowed = (await api.getMcpPushCeiling()).allowed;
		} catch {
			failed = true;
		}
	}

	async function change(next: boolean) {
		if (allowed === null || busy) return;
		const previous = allowed;
		allowed = next;
		busy = true;
		try {
			allowed = (await api.setMcpPushCeiling(next)).allowed;
			(next ? toasts.success : toasts.info)(next ? 'Push to agent sessions allowed.' : 'Push to agent sessions turned off for every user.');
		} catch (err) {
			allowed = previous;
			version += 1;
			toasts.error(parseApiError(err).message || 'Could not save the change.');
		} finally {
			busy = false;
		}
	}

	onMount(load);
</script>

<DetailSection label="Agent sessions">
	{#if failed}
		<button type="button" class="text-sm text-fg-muted underline-offset-2 hover:text-fg hover:underline" onclick={load}>Could not load this setting. Retry</button>
	{:else if allowed !== null}
		{#key version}
			<div class="flex items-start justify-between gap-6" data-testid="mcp-push-ceiling">
				<div>
					<p class="mb-1 text-sm font-medium text-fg">Allow push to agent sessions</p>
					<p class="text-sm text-fg-muted">Lets users have finished generations pushed into their connected agent sessions. Each user can still turn it off.</p>
				</div>
				<Switch testid="mcp-push-ceiling-switch" label="Allow push to agent sessions" checked={allowed} {busy} onchange={change} />
			</div>
		{/key}
	{/if}
</DetailSection>
