import { derived, type Readable } from 'svelte/store';
import { authStore } from '$lib/stores/auth';
import { replaceSlotContributions, slotContributions } from './slotContributionStore';

/** One plugin `contributions:` entry, as returned by `/api/plugins/frontend-extensions`. */
export interface SlotContribution {
	plugin_id: string;
	slot: string;
	component: string;
	label?: string | null;
	icon?: string | null;
	route?: string | null;
	order: number;
	require_role?: string | null;
	frame?: 'shell' | 'bare';
}

/** Replaces the full contribution set (called by `plugin-api/extensionRefresh.ts` on every refresh). */
export function setContributions(contributions: SlotContribution[]): void {
	replaceSlotContributions(contributions);
}

/**
 * Contributions for `slot`, sorted by `order` ascending and filtered by
 * `require_role` against the current user's `account_type` - mirrors
 * `Sidebar.svelte`'s existing plugin-nav-item role filter.
 */
export function contributionsForSlot(slot: string): Readable<SlotContribution[]> {
	return derived([slotContributions, authStore], ([$contributions, $auth]) =>
		$contributions
			.filter((c) => c.slot === slot)
			.filter((c) => !c.require_role || c.require_role === $auth.user?.account_type)
			.sort((a, b) => a.order - b.order)
	);
}
