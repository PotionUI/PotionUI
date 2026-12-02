import { bindApi, getStoryline, listStorylines, errorMessage, type HostApi } from './api.ts';
import type { Storyline, StorylineSummary } from './types.ts';

const REFETCH_DEBOUNCE_MS = 250;
const POLL_MS = 15000;

interface StoreState {
	storyline: Storyline | null;
	storylines: StorylineSummary[];
	loading: boolean;
	listLoading: boolean;
	error: string | null;
	listError: string | null;
}

export const store: StoreState = $state({
	storyline: null,
	storylines: [],
	loading: false,
	listLoading: false,
	error: null,
	listError: null
});

let currentId: string | null = null;
let timer: ReturnType<typeof setTimeout> | null = null;
let poll: ReturnType<typeof setInterval> | null = null;
let seq = 0;
let offSocket: (() => void) | null = null;

export type SocketFactory = (onMessage: (message: { type?: string; storyline_id?: string }) => void) => (() => void) | null;
let socketFactory: SocketFactory | null = null;

export function configureStore(host: HostApi, sockets: SocketFactory | null = null): void {
	bindApi(host);
	socketFactory = sockets;
}

export async function loadList(): Promise<void> {
	store.listLoading = true;
	store.listError = null;
	try {
		store.storylines = await listStorylines();
	} catch (error) {
		store.listError = errorMessage(error, 'Could not load storylines');
	} finally {
		store.listLoading = false;
	}
}

async function fetchCurrent(showLoading: boolean): Promise<void> {
	if (!currentId) return;
	const id = currentId;
	const mine = ++seq;
	if (showLoading) store.loading = true;
	try {
		const next = await getStoryline(id);
		if (mine === seq && id === currentId) {
			store.storyline = next;
			store.error = null;
		}
	} catch (error) {
		if (mine === seq && id === currentId) store.error = errorMessage(error, 'Could not load this storyline');
	} finally {
		if (mine === seq) store.loading = false;
	}
}

export function refresh(): Promise<void> {
	if (timer) {
		clearTimeout(timer);
		timer = null;
	}
	return fetchCurrent(false);
}

function scheduleRefetch(): void {
	if (timer) clearTimeout(timer);
	timer = setTimeout(() => {
		timer = null;
		void fetchCurrent(false);
	}, REFETCH_DEBOUNCE_MS);
}

export function handleSocketMessage(message: { type?: string; storyline_id?: string } | null | undefined): void {
	if (!message || message.type !== 'storyline_updated') return;
	if (message.storyline_id && message.storyline_id !== currentId) {
		void loadList();
		return;
	}
	scheduleRefetch();
}

export function openStoryline(id: string): void {
	if (id === currentId && store.storyline) return;
	closeStoryline();
	currentId = id;
	store.storyline = null;
	store.error = null;
	void fetchCurrent(true);
	offSocket = socketFactory ? socketFactory(handleSocketMessage) : null;
	poll = setInterval(() => {
		if (typeof document === 'undefined' || document.visibilityState === 'visible') void fetchCurrent(false);
	}, POLL_MS);
}

export function closeStoryline(): void {
	currentId = null;
	seq++;
	if (timer) clearTimeout(timer);
	if (poll) clearInterval(poll);
	timer = null;
	poll = null;
	offSocket?.();
	offSocket = null;
	store.storyline = null;
	store.loading = false;
	store.error = null;
}

export function disposeStore(): void {
	closeStoryline();
	bindApi(null);
	socketFactory = null;
}
