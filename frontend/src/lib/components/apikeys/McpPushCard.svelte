<script lang="ts">
	import { onMount } from 'svelte';
	import { Card, Switch } from '$lib/components/ui';
	import { api } from '$lib/services/api/index';
	import type { McpPushState } from '$lib/services/api/mcpPush';
	import { parseApiError } from '$lib/utils/apiErrors';
	import { toasts } from '$lib/stores/toast';

	let push = $state<McpPushState | null>(null);
	let failed = $state(false);
	let busy = $state(false);
	let version = $state(0);

	async function load() {
		failed = false;
		try {
			push = await api.getMcpPush();
		} catch {
			failed = true;
		}
	}

	async function change(next: boolean) {
		if (!push || busy) return;
		const previous = push;
		push = { ...push, enabled: next };
		busy = true;
		try {
			push = await api.setMcpPush(next);
			(next ? toasts.success : toasts.info)(next ? 'Agent sessions will be told when a generation finishes.' : 'Push to agent sessions turned off.');
		} catch (err) {
			push = previous;
			version += 1;
			toasts.error(parseApiError(err).message || 'Could not save the change.');
		} finally {
			busy = false;
		}
	}

	onMount(load);
</script>

{#if push || failed}
	<Card>
		<h2 class="label !mb-3">Agent sessions</h2>
		{#if failed}
			<button type="button" class="text-sm text-fg-muted underline-offset-2 hover:text-fg hover:underline" onclick={load}>Could not load this setting. Retry</button>
		{:else if push}
			{#key version}
				<div class="flex items-start justify-between gap-6" data-testid="mcp-push">
					<div>
						<p class="mb-1 text-sm font-medium text-fg">Push to agent sessions</p>
						<p class="text-sm text-fg-muted">Tell your connected agent sessions the moment a generation finishes.</p>
						{#if !push.allowed}
							<p class="mt-1 text-sm text-fg-subtle" data-testid="mcp-push-locked">Turned off by an administrator.</p>
						{:else}
							<p class="mt-1 text-sm text-fg-subtle">
								Connect a session by running <span class="font-mono">scripts/agent/potionui_channel.py</span> as a channel.
							</p>
						{/if}
					</div>
					<Switch
						testid="mcp-push-switch"
						label="Push to agent sessions"
						checked={push.enabled && push.allowed}
						disabled={!push.allowed}
						{busy}
						onchange={change}
					/>
				</div>
			{/key}
		{/if}
	</Card>
{/if}
