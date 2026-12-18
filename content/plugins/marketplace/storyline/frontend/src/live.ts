export type Outcome = 'ok' | 'missing' | 'error';
export type Message = { type?: string; storyline_id?: string } | null | undefined;

export interface LiveDeps {
	fetchList: () => Promise<void>;
	fetchCurrent: (id: string) => Promise<Outcome>;
	onMissing: () => void;
	openSocket: ((onMessage: (message: Message) => void, onState: (up: boolean) => void) => (() => void) | null) | null;
	debounceMs?: number;
	pollMs?: number;
	visible?: () => boolean;
}

export interface Live {
	start(): void;
	stop(): void;
	setCurrent(id: string | null): void;
	handle(message: Message): void;
	refreshCurrent(): Promise<void>;
	isSocketUp(): boolean;
}

export function sameData(a: unknown, b: unknown): boolean {
	if (a === b) return true;
	if (a === null || b === null || typeof a !== 'object' || typeof b !== 'object') return false;
	return JSON.stringify(a) === JSON.stringify(b);
}

export function createLive(deps: LiveDeps): Live {
	const debounceMs = deps.debounceMs ?? 250;
	const pollMs = deps.pollMs ?? 15000;
	const visible = deps.visible ?? (() => typeof document === 'undefined' || document.visibilityState === 'visible');
	let current: string | null = null;
	let listTimer: ReturnType<typeof setTimeout> | null = null;
	let currentTimer: ReturnType<typeof setTimeout> | null = null;
	let poll: ReturnType<typeof setInterval> | null = null;
	let closeSocket: (() => void) | null = null;
	let up = false;
	let running = false;

	const refreshCurrent = async () => {
		if (!current) return;
		const id = current;
		const outcome = await deps.fetchCurrent(id);
		if (outcome === 'missing' && id === current) {
			current = null;
			deps.onMissing();
		}
	};

	const scheduleList = () => {
		if (listTimer) clearTimeout(listTimer);
		listTimer = setTimeout(() => {
			listTimer = null;
			void deps.fetchList();
		}, debounceMs);
	};

	const scheduleCurrent = () => {
		if (currentTimer) clearTimeout(currentTimer);
		currentTimer = setTimeout(() => {
			currentTimer = null;
			void refreshCurrent();
		}, debounceMs);
	};

	const syncPoll = () => {
		const need = running && !up;
		if (need && !poll) {
			poll = setInterval(() => {
				if (!visible()) return;
				void deps.fetchList();
				void refreshCurrent();
			}, pollMs);
		} else if (!need && poll) {
			clearInterval(poll);
			poll = null;
		}
	};

	return {
		start() {
			if (running) return;
			running = true;
			closeSocket =
				deps.openSocket?.(
					(message) => this.handle(message),
					(state) => {
						const wasDown = !up;
						up = state;
						syncPoll();
						if (state && wasDown) {
							scheduleList();
							if (current) scheduleCurrent();
						}
					}
				) ?? null;
			syncPoll();
		},
		stop() {
			running = false;
			if (listTimer) clearTimeout(listTimer);
			if (currentTimer) clearTimeout(currentTimer);
			listTimer = null;
			currentTimer = null;
			closeSocket?.();
			closeSocket = null;
			up = false;
			syncPoll();
		},
		setCurrent(id) {
			current = id;
			if (currentTimer) clearTimeout(currentTimer);
			currentTimer = null;
		},
		handle(message) {
			if (!message || message.type !== 'storyline_updated') return;
			scheduleList();
			if (current && (!message.storyline_id || message.storyline_id === current)) scheduleCurrent();
		},
		refreshCurrent,
		isSocketUp: () => up
	};
}
