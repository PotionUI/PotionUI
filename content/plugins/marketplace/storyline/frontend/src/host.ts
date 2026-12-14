type Level = 'success' | 'error' | 'info' | 'warning';

interface PotionHost {
	notifications?: { toast?: (level: Level, message: string, duration?: number) => void };
	confirm?: (options: Record<string, unknown>) => Promise<boolean>;
	layers?: { overlayLayer?: (node: HTMLElement, tier?: string) => { destroy?: () => void } | void };
	registerIcon?: (name: string, paths: string[]) => boolean;
	generation?: { subscribe?: (id: string, handler: (event: any) => void) => () => void };
	components?: Record<string, { mount: (el: HTMLElement, props: any) => unknown; unmount: (handle: unknown) => void }>;
	keyboard?: { suppress?: () => () => void };
}

function host(): PotionHost | undefined {
	return typeof window === 'undefined' ? undefined : (window as any).__potionui;
}

export function toast(level: Level, message: string, duration?: number): void {
	const fn = host()?.notifications?.toast;
	if (typeof fn === 'function') fn(level, message, duration);
}

export async function confirmAction(options: {
	title?: string;
	message: string;
	confirmLabel?: string;
	variant?: 'danger' | 'warning' | 'info' | 'success';
}): Promise<boolean> {
	const fn = host()?.confirm;
	if (typeof fn === 'function') return Boolean(await fn({ cancelLabel: 'Cancel', ...options }));
	return typeof window !== 'undefined' && typeof window.confirm === 'function' ? window.confirm(options.message) : false;
}

export function overlayLayer(node: HTMLElement, tier: string = 'overlay') {
	const action = host()?.layers?.overlayLayer;
	if (typeof action === 'function') return action(node, tier) ?? { destroy() {} };
	node.style.zIndex = '1000';
	return { destroy() {} };
}

export function suppressShortcuts(): () => void {
	const release = host()?.keyboard?.suppress?.();
	return typeof release === 'function' ? release : () => {};
}

const ICONS: Record<string, string[]> = {
	'sl-activity': ['M22 12h-4l-3 9L9 3l-3 9H2'],
	'sl-skip-back': ['M19 20L9 12l10-8v16z', 'M5 19V5'],
	'sl-skip-fwd': ['M5 4l10 8-10 8V4z', 'M19 5v14'],
	'sl-storyline': ['M3 5h5v10H3z', 'M9.5 5h5v10h-5z', 'M16 5h5v10h-5z', 'M3 19h18'],
	'sl-comment': ['M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z']
};

export function registerIcons(): void {
	const register = host()?.registerIcon;
	if (typeof register !== 'function') return;
	for (const [name, paths] of Object.entries(ICONS)) register(name, paths);
}

export function followGeneration(id: string, handler: (event: any) => void): () => void {
	const subscribe = host()?.generation?.subscribe;
	return typeof subscribe === 'function' ? subscribe(id, handler) : () => {};
}

export function mountPicker(
	props: Record<string, unknown>
): () => void {
	const entry = host()?.components?.MediaPickerModal;
	if (!entry) return () => {};
	const el = document.body.appendChild(document.createElement('div'));
	const handle = entry.mount(el, { isOpen: true, ...props });
	let closed = false;
	return () => {
		if (closed) return;
		closed = true;
		entry.unmount(handle);
		el.remove();
	};
}

export interface ButtonSpec {
	label: string;
	variant?: 'primary' | 'secondary' | 'ghost';
	icon?: string;
	onclick: () => void;
}

export function mountButtons(el: HTMLElement, specs: ButtonSpec[]): () => void {
	const entry = host()?.components?.Button;
	if (!entry) return () => {};
	const row = document.createElement('div');
	row.style.cssText = 'display:flex;gap:8px;flex-wrap:wrap;justify-content:center';
	el.append(row);
	const handles = specs.map((spec) => {
		const slot = document.createElement('div');
		row.append(slot);
		return entry.mount(slot, { variant: spec.variant ?? 'secondary', size: 'md', icon: spec.icon, onclick: spec.onclick, children: spec.label });
	});
	return () => {
		handles.forEach((h) => entry.unmount(h));
		row.remove();
	};
}
