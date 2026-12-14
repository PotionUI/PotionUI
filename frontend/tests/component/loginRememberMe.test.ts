import { describe, it, expect, vi, afterEach } from 'vitest';
import type { Writable } from 'svelte/store';
import { settle } from './helpers/settle';

type PageStore = Writable<{ url: URL }>;

vi.mock('$lib/services/api/index', () => ({
	api: {
		getSetupStatus: vi.fn().mockResolvedValue(null),
		getLoginProviders: vi.fn().mockResolvedValue([])
	}
}));

vi.mock('$lib/stores/auth', () => ({
	authStore: {
		finishSignIn: vi.fn(),
		login: vi.fn(),
		subscribe: (fn: (v: unknown) => void) => {
			fn({ isAuthenticated: false, loading: false, error: null, user: null, token: null });
			return () => {};
		}
	}
}));

const page = (await import('$app/stores')).page as unknown as PageStore;
const { default: LoginPage } = await import('../../src/routes/login/+page.svelte');
const { createClassComponent } = await import('svelte/legacy');

let destroy: (() => void) | undefined;

async function mountPage() {
	page.set({ url: new URL('http://localhost/login') });
	const target = document.createElement('div');
	document.body.appendChild(target);
	const component = createClassComponent({ component: LoginPage as never, target, props: {} });
	destroy = () => {
		component.$destroy();
		target.remove();
	};
	await settle(10);
	const checkbox = target.querySelector<HTMLInputElement>('#remember-me');
	expect(checkbox).not.toBeNull();
	return checkbox!;
}

afterEach(() => {
	destroy?.();
	destroy = undefined;
	localStorage.clear();
});

describe('login page stay signed in', () => {
	it('ticks and unticks when the drawn box is clicked', async () => {
		const checkbox = await mountPage();
		const box = checkbox.parentElement!;

		box.click();
		expect(checkbox.checked).toBe(true);

		box.click();
		expect(checkbox.checked).toBe(false);
	});

	it('ticks when the words next to the box are clicked', async () => {
		const checkbox = await mountPage();
		const words = [...checkbox.closest('label')!.querySelectorAll('span')].find(
			(span) => span.textContent === 'Stay signed in'
		)!;

		words.click();
		expect(checkbox.checked).toBe(true);
	});
});
