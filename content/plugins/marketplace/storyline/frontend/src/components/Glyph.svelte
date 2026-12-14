<script>
	const PATHS = {
		back: ['M15 18l-6-6 6-6'],
		forward: ['M9 18l6-6-6-6'],
		plus: ['M12 5v14M5 12h14'],
		minus: ['M5 12h14'],
		check: ['M20 6L9 17l-5-5'],
		x: ['M18 6L6 18M6 6l12 12'],
		more: ['M5 12h.01M12 12h.01M19 12h.01'],
		play: ['M7 4.5v15l12-7.5z'],
		pause: ['M8 5v14M16 5v14'],
		skipBack: ['M19 20L9 12l10-8v16z', 'M5 19V5'],
		skipFwd: ['M5 4l10 8-10 8V4z', 'M19 5v14'],
		activity: ['M22 12h-4l-3 9L9 3l-3 9H2'],
		comment: ['M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z'],
		clip: ['M4 3h16a1 1 0 0 1 1 1v16a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1z', 'M7 3v18M17 3v18M3 8h4M3 16h4M17 8h4M17 16h4'],
		image: ['M5 3h14a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2z', 'M8.5 10a1.5 1.5 0 1 0 0-3 1.5 1.5 0 0 0 0 3z', 'M21 15l-5-5L5 21'],
		plug: ['M12 22v-5', 'M9 8V2M15 8V2', 'M18 8v5a4 4 0 0 1-4 4h-4a4 4 0 0 1-4-4V8z'],
		user: ['M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2', 'M12 11a4 4 0 1 0 0-8 4 4 0 0 0 0 8z'],
		trash: ['M3 6h18', 'M8 6V4h8v2', 'M19 6l-1 14H6L5 6'],
		move: ['M5 9l-3 3 3 3M9 5l3-3 3 3M15 19l-3 3-3-3M19 9l3 3-3 3M2 12h20M12 2v20'],
		expand: ['M8 3H5a2 2 0 0 0-2 2v3M21 8V5a2 2 0 0 0-2-2h-3M3 16v3a2 2 0 0 0 2 2h3M16 21h3a2 2 0 0 0 2-2v-3'],
		loop: ['M17 2l4 4-4 4', 'M3 11v-1a4 4 0 0 1 4-4h14', 'M7 22l-4-4 4-4', 'M21 13v1a4 4 0 0 1-4 4H3'],
		clock: ['M12 21a9 9 0 1 0 0-18 9 9 0 0 0 0 18z', 'M12 7v5l3 2'],
		storyline: ['M3 5h5v10H3z', 'M9.5 5h5v10h-5z', 'M16 5h5v10h-5z', 'M3 19h18'],
		history: ['M12 21a9 9 0 1 0-9-9', 'M3 4v5h5', 'M12 7v5l3 2'],
		edit: ['M12 20h9', 'M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4z'],
		sparkle: ['M12 3l1.9 5.1L19 10l-5.1 1.9L12 17l-1.9-5.1L5 10l5.1-1.9z'],
		search: ['M11 19a8 8 0 1 0 0-16 8 8 0 0 0 0 16z', 'M21 21l-4.35-4.35'],
		arrowRight: ['M5 12h14M13 6l6 6-6 6']
	};

	let { name, size = 16, class: className = '' } = $props();
	const paths = $derived(PATHS[name] ?? []);
</script>

<svg
	class={className}
	width={size}
	height={size}
	viewBox="0 0 24 24"
	fill="none"
	stroke="currentColor"
	stroke-width="2"
	stroke-linecap="round"
	stroke-linejoin="round"
	aria-hidden="true"
>
	{#each paths as d}
		<path {d} />
	{/each}
</svg>
