export interface RouteState {
	storyline: string | null;
	block: string | null;
	frame: string | null;
	clip: string | null;
	compare: [string, string] | null;
	animatic: boolean;
}

export type RoutePatch = Partial<Record<'storyline' | 'block' | 'frame' | 'clip' | 'compare', string | null>> & {
	animatic?: boolean | null;
};

export function parseRoute(search: string): RouteState {
	const params = new URLSearchParams(search.startsWith('?') ? search.slice(1) : search);
	const compareRaw = params.get('compare');
	const parts = compareRaw ? compareRaw.split(',').filter(Boolean) : [];
	return {
		storyline: params.get('storyline') || null,
		block: params.get('block') || null,
		frame: params.get('frame') || null,
		clip: params.get('clip') || null,
		compare: parts.length === 2 ? [parts[0], parts[1]] : null,
		animatic: params.get('animatic') === '1'
	};
}

export function buildQuery(state: RouteState): string {
	const params = new URLSearchParams();
	if (state.storyline) {
		params.set('storyline', state.storyline);
		if (state.block) params.set('block', state.block);
		if (state.block && state.frame) params.set('frame', state.frame);
		if (state.clip) params.set('clip', state.clip);
		if (state.compare) params.set('compare', state.compare.join(','));
		if (state.animatic) params.set('animatic', '1');
	}
	const text = params.toString();
	return text ? `?${text}` : '';
}

export function applyPatch(state: RouteState, patch: RoutePatch): RouteState {
	const next: RouteState = { ...state };
	if ('storyline' in patch) {
		next.storyline = patch.storyline ?? null;
		if (next.storyline !== state.storyline) {
			next.block = null;
			next.frame = null;
			next.clip = null;
			next.compare = null;
			next.animatic = false;
		}
	}
	if ('block' in patch) next.block = patch.block ?? null;
	if ('frame' in patch) next.frame = patch.frame ?? null;
	if ('clip' in patch) next.clip = patch.clip ?? null;
	if ('compare' in patch) {
		const parts = patch.compare ? patch.compare.split(',').filter(Boolean) : [];
		next.compare = parts.length === 2 ? [parts[0], parts[1]] : null;
	}
	if ('animatic' in patch) next.animatic = Boolean(patch.animatic);
	return next;
}

export type View = 'list' | 'board' | 'block' | 'clip' | 'animatic';

export function viewOf(state: RouteState): View {
	if (!state.storyline) return 'list';
	if (state.animatic) return 'animatic';
	if (state.block) return 'block';
	if (state.clip) return 'clip';
	return 'board';
}
