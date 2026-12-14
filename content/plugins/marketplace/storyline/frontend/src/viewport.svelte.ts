export const viewport = $state({ narrow: false, width: 1280 });

export function watchViewport(): () => void {
	if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') return () => {};
	const query = window.matchMedia('(max-width: 767px)');
	const apply = () => {
		viewport.narrow = query.matches;
		viewport.width = window.innerWidth;
	};
	apply();
	query.addEventListener('change', apply);
	window.addEventListener('resize', apply);
	return () => {
		query.removeEventListener('change', apply);
		window.removeEventListener('resize', apply);
	};
}
