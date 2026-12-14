<script>
	let { size = 14 } = $props();
</script>

<svg class="sl-spin" width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" aria-hidden="true">
	<path d="M12 3a9 9 0 1 0 9 9" />
</svg>

<style>
	.sl-spin {
		animation: sl-rot 0.9s linear infinite;
	}
	@keyframes sl-rot {
		to {
			transform: rotate(360deg);
		}
	}
	@media (prefers-reduced-motion: reduce) {
		.sl-spin {
			animation-duration: 3s;
		}
	}
</style>
