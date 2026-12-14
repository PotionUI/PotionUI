export type Zoom = 's' | 'm' | 'l';

function read(key: string, fallback: string): string {
	try {
		return localStorage.getItem(key) ?? fallback;
	} catch {
		return fallback;
	}
}

function write(key: string, value: string): void {
	try {
		localStorage.setItem(key, value);
	} catch {
		return;
	}
}

const stored = read('storyline:zoom', 'm');

export const prefs = $state({
	zoom: (stored === 's' || stored === 'l' ? stored : 'm') as Zoom,
	drawer: null as null | 'comments' | 'activity'
});

export function setZoom(zoom: Zoom): void {
	prefs.zoom = zoom;
	write('storyline:zoom', zoom);
}

export function seenAt(storylineId: string): number {
	return Number(read(`storyline:seen:${storylineId}`, '0')) || 0;
}

export function markSeen(storylineId: string, at: number = Date.now()): void {
	write(`storyline:seen:${storylineId}`, String(at));
}

export const flow = $state({ framesFor: null as string | null });

export function requestFrames(blockId: string): void {
	flow.framesFor = blockId;
}
