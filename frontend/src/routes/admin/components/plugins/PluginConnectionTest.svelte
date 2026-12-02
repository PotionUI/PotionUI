<script lang="ts">
	import { Alert, Button } from '$lib/components/ui';
	import { testProviderConnection } from '$lib/services/admin-api';

	let {
		provider,
		unsaved = false
	}: {
		provider: string;
		unsaved?: boolean;
	} = $props();

	let testing = $state(false);
	let result = $state<{ ok: boolean; summary: string } | null>(null);

	async function run() {
		testing = true;
		try {
			const response = await testProviderConnection(provider);
			if (response.success && response.data) result = response.data;
			else result = { ok: false, summary: response.message || 'The connection test failed.' };
		} catch {
			result = { ok: false, summary: 'The connection test failed.' };
		} finally {
			testing = false;
		}
	}

	$effect(() => {
		if (unsaved) result = null;
	});
</script>

<div class="mt-2 space-y-2">
	<div class="flex flex-wrap items-center gap-3">
		<Button size="sm" variant="secondary" icon="refresh" loading={testing} disabled={unsaved} onclick={run}>
			Test connection
		</Button>
		{#if unsaved}
			<span class="text-xs text-fg-subtle">Save the key to test it.</span>
		{/if}
	</div>
	{#if result && !unsaved}
		<Alert variant={result.ok ? 'success' : 'danger'} density="compact" icon>{result.summary}</Alert>
	{/if}
</div>
