export function formatDuration(ms: number): string {
	const safe = Math.max(0, Math.round(ms / 100) * 100);
	const minutes = Math.floor(safe / 60000);
	const seconds = Math.floor((safe % 60000) / 1000);
	const tenth = Math.floor((safe % 1000) / 100);
	return `${minutes}:${String(seconds).padStart(2, '0')}${tenth ? `.${tenth}` : ''}`;
}

export function formatTimecode(ms: number): string {
	const safe = Math.max(0, Math.round(ms));
	const minutes = Math.floor(safe / 60000);
	const seconds = Math.floor((safe % 60000) / 1000);
	const hundredths = Math.floor((safe % 1000) / 10);
	return `${String(minutes).padStart(2, '0')}:${String(seconds).padStart(2, '0')}.${String(hundredths).padStart(2, '0')}`;
}

export function formatSeconds(ms: number): string {
	const value = Math.round(ms / 100) / 10;
	return `${Number.isInteger(value) ? value : value.toFixed(1)}s`;
}

export function parseSeconds(text: string): number | null {
	const value = Number.parseFloat(text.trim().replace(/s$/i, '').replace(',', '.'));
	if (!Number.isFinite(value) || value < 0) return null;
	return Math.round(value * 1000);
}

export function relativeTime(iso: string, now: number = Date.now()): string {
	const then = Date.parse(iso);
	if (!Number.isFinite(then)) return '';
	const seconds = Math.max(0, Math.round((now - then) / 1000));
	if (seconds < 45) return 'just now';
	const minutes = Math.round(seconds / 60);
	if (minutes < 60) return `${minutes} min ago`;
	const hours = Math.round(minutes / 60);
	if (hours < 24) return `${hours} h ago`;
	const days = Math.round(hours / 24);
	if (days < 7) return `${days} d ago`;
	const weeks = Math.round(days / 7);
	if (weeks < 9) return `${weeks} w ago`;
	return new Date(then).toLocaleDateString();
}

export function frameLetter(index: number): string {
	let n = Math.max(0, index);
	let out = '';
	do {
		out = String.fromCharCode(65 + (n % 26)) + out;
		n = Math.floor(n / 26) - 1;
	} while (n >= 0);
	return out;
}

export function pluralize(count: number, one: string, many: string = `${one}s`): string {
	return `${count} ${count === 1 ? one : many}`;
}
