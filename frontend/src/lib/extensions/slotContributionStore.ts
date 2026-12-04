import { writable, type Readable } from 'svelte/store';
import type { SlotContribution } from './extensionSlots';

const store = writable<SlotContribution[]>([]);

export const slotContributions: Readable<SlotContribution[]> = { subscribe: store.subscribe };

export function replaceSlotContributions(contributions: SlotContribution[]): void {
	store.set(contributions);
}
