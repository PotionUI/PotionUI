import { bindApi, getStoryline, listStorylines, errorMessage, type HostApi } from './api.ts';
import { createLive, sameData, type Live, type Message, type Outcome } from './live.ts';
import type { Storyline, StorylineSummary } from './types.ts';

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

export type SocketFactory = (onMessage: (message: Message) => void, onState?: (up: boolean) => void) => (() => void) | null;

let currentId: string | null = null;
let seq = 0;
let live: Live | null = null;

export async function loadList(): Promise<void> {
	if (!store.storylines.length) store.listLoading = true;
	try {
		store.storylines = await listStorylines();
		store.listError = null;
	} catch (error) {
		store.listError = errorMessage(error, 'Could not load storylines');
	} finally {
		store.listLoading = false;
	}
}

async function fetchCurrent(id: string, showLoading = false): Promise<Outcome> {
	const mine = ++seq;
	if (showLoading) store.loading = true;
	try {
		const next = await getStoryline(id);
		if (mine === seq && id === currentId) {
			if (!sameData(store.storyline, next)) store.storyline = next;
			store.error = null;
		}
		return 'ok';
	} catch (error) {
		if ((error as { status?: number })?.status === 404) return 'missing';
		if (mine === seq && id === currentId) store.error = errorMessage(error, 'Could not load this storyline');
		return 'error';
	} finally {
		if (mine === seq) store.loading = false;
	}
}

export function configureStore(host: HostApi, sockets: SocketFactory | null, onMissing: () => void): void {
	bindApi(host);
	live?.stop();
	live = createLive({
		fetchList: loadList,
		fetchCurrent: (id) => fetchCurrent(id),
		onMissing: () => {
			currentId = null;
			store.storyline = null;
			onMissing();
		},
		openSocket: sockets
	});
	live.start();
}

export function refresh(): Promise<void> {
	return live ? live.refreshCurrent() : Promise.resolve();
}

export async function openStoryline(id: string): Promise<void> {
	if (id === currentId && store.storyline) return;
	currentId = id;
	live?.setCurrent(id);
	store.storyline = null;
	store.error = null;
	const outcome = await fetchCurrent(id, true);
	if (outcome === 'missing' && id === currentId) {
		currentId = null;
		live?.setCurrent(null);
		store.error = 'This storyline no longer exists';
	}
}

export function closeStoryline(): void {
	currentId = null;
	seq++;
	live?.setCurrent(null);
	store.storyline = null;
	store.loading = false;
	store.error = null;
}

export function disposeStore(): void {
	closeStoryline();
	live?.stop();
	live = null;
	bindApi(null);
}
