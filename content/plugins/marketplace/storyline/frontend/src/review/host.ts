export interface ConfirmOptions {
	title?: string;
	message: string;
	variant?: 'danger' | 'warning' | 'info';
	confirmLabel?: string;
	cancelLabel?: string;
}

export interface GenerationEvent {
	type: string;
	progress?: number | null;
	current_step?: string | null;
	data?: { progress?: number | null } | null;
}

let injected: any = null;

export function bindHost(host: any): void {
	injected = host ?? null;
}

function api(): any {
	return typeof window === 'undefined' ? undefined : (window as any).__potionui;
}

export function hostComponents(): Record<string, any> | undefined {
	return injected?.hostComponents ?? api()?.components;
}

export async function confirmAction(options: ConfirmOptions): Promise<boolean> {
	const host = injected?.confirm ?? api()?.confirm;
	if (typeof host !== 'function') return false;
	return Boolean(await host(options));
}

export function toast(level: 'success' | 'error' | 'info' | 'warning', message: string): void {
	if (typeof injected?.toast === 'function') {
		injected.toast(level, message);
		return;
	}
	const notifications = api()?.notifications;
	if (typeof notifications?.toast === 'function') notifications.toast(level, message);
}

export function subscribeGeneration(generationId: string, handler: (event: GenerationEvent) => void): () => void {
	const subscribe = api()?.generation?.subscribe;
	if (typeof subscribe !== 'function') return () => {};
	const off = subscribe(generationId, handler);
	return typeof off === 'function' ? off : () => {};
}

export function progressOf(event: GenerationEvent): number | null {
	const raw = event.progress ?? event.data?.progress;
	if (typeof raw !== 'number' || !Number.isFinite(raw)) return null;
	return Math.max(0, Math.min(1, raw > 1 ? raw / 100 : raw));
}

export function generationHref(generationId: string): string {
	return `/history?generation=${encodeURIComponent(generationId)}`;
}

export function shortId(id: string | null | undefined): string {
	return id ? id.replace(/-/g, '').slice(0, 7) : '';
}

export function isTypingTarget(target: EventTarget | null): boolean {
	const el = target as HTMLElement | null;
	if (!el || typeof el.tagName !== 'string') return false;
	const tag = el.tagName;
	return tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || el.isContentEditable === true;
}
