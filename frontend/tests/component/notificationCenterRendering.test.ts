// @vitest-environment jsdom
import { describe, it, expect, vi, afterEach } from 'vitest';
import { writable } from 'svelte/store';
import { flushSync } from 'svelte';

const notificationTypes = [
	{
		key: 'generation.completed',
		label: 'Generation completed',
		description: '',
		category: 'generation',
		default_enabled: true,
		enabled: true
	},
	{
		key: 'system.plugins',
		label: 'Plugin lifecycle events',
		description: '',
		category: 'system',
		default_enabled: true,
		enabled: true
	},
	{
		key: 'inspiration.comment',
		label: 'Inspiration comments',
		description: '',
		category: 'inspirations',
		default_enabled: true,
		enabled: true
	}
];

const notificationsApiMock = {
	listNotifications: vi.fn().mockResolvedValue({ success: true, data: { notifications: [], unread_count: 0 } }),
	markNotificationRead: vi.fn().mockResolvedValue({ success: true }),
	markAllNotificationsRead: vi.fn().mockResolvedValue({ success: true, data: { updated: 0 } }),
	deleteNotification: vi.fn().mockResolvedValue({ success: true }),
	clearNotifications: vi.fn().mockResolvedValue({ success: true, data: { deleted: 0 } }),
	getNotificationTypes: vi
		.fn()
		.mockResolvedValue({ success: true, data: { types: notificationTypes, sound: false, chat_sound: false } }),
	updateNotificationPreferences: vi.fn()
};

vi.mock('$lib/services/api', () => ({ api: notificationsApiMock }));

vi.mock('$lib/services/api/index', () => ({
	api: {
		...notificationsApiMock,
		getClient: () => ({ get: vi.fn().mockResolvedValue({ data: { success: true, data: {} } }) }),
		getBaseURL: () => '',
		getToken: () => null,
		setOnAuthExpired: vi.fn(),
		setOnTokenRefreshed: vi.fn(),
		getReadiness: vi.fn().mockResolvedValue({ overall: 'ready' }),
		getKeybindings: vi.fn().mockResolvedValue({ success: true, data: { keybindings: [] } })
	}
}));

vi.mock('$lib/plugin-api/extensionRefresh', () => ({
	refreshPluginExtensions: vi.fn(() => Promise.resolve())
}));

vi.mock('$lib/stores/auth', () => ({
	authStore: writable({ isAuthenticated: true, token: null, user: null, loading: false, error: null })
}));

vi.mock('$lib/stores/keybindings', () => ({
	keybindingsStore: {
		subscribe: writable({ bindings: [], helpPanelOpen: false, loaded: false }).subscribe,
		registerHandler: vi.fn(),
		unregisterHandler: vi.fn(),
		openHelp: vi.fn(),
		toggleHelp: vi.fn()
	},
	shortcutLabels: writable<Record<string, string | undefined>>({})
}));

vi.mock('$lib/services/admin-api', () => ({
	getBackends: vi.fn().mockResolvedValue({ success: true, data: [] }),
	invokeBackendQuickAction: vi.fn()
}));

const { notifications } = await import('$lib/stores/notifications');
const { default: NotificationPanel } = await import('$lib/components/notifications/NotificationPanel.svelte');
const { default: Sidebar } = await import('$lib/components/Sidebar.svelte');
const { createClassComponent } = await import('svelte/legacy');

type AppNotification = Parameters<typeof notifications.add>[0];

function makeNotification(overrides: Partial<AppNotification> = {}): AppNotification {
	return {
		id: overrides.id ?? crypto.randomUUID(),
		user_id: 'u1',
		category: 'generation',
		type: '',
		level: 'info',
		title: 'Title',
		message: 'Message',
		metadata: null,
		source: 'core',
		read: false,
		created_at: new Date().toISOString(),
		...overrides
	};
}

let mounted: { target: HTMLDivElement; component: ReturnType<typeof createClassComponent> } | null = null;

function mountComponent(component: unknown, props: Record<string, unknown> = {}) {
	const target = document.createElement('div');
	document.body.appendChild(target);
	const instance = createClassComponent({ component: component as never, target, props });
	mounted = { target, component: instance };
	return mounted;
}

async function settle() {
	await new Promise((r) => setTimeout(r, 0));
	flushSync();
}

afterEach(() => {
	mounted?.component.$destroy();
	mounted?.target.remove();
	mounted = null;
	notifications.reset();
	vi.clearAllMocks();
});

describe('NotificationPanel note notifications', () => {
	const NOTES = [
		makeNotification({
			id: 'reply',
			category: 'notes',
			type: 'note.reply',
			title: 'Claude replied to a note',
			message: 'Hand merges with chin',
			metadata: { generation_id: '7f3a9c1234', client: 'Claude Desktop', link: '/history?generation=7f3a9c1234&note=n1' }
		}),
		makeNotification({ id: 'resolved', category: 'notes', type: 'note.resolved', title: 'Claude resolved a note', read: true }),
		makeNotification({ id: 'flagged', category: 'notes', type: 'note.flagged', title: 'Claude flagged a finding' })
	];

	it('shows an icon, the generation and client, an Open note link and the MCP footer', async () => {
		for (const item of NOTES) notifications.add(item);
		notifications.openPanel();
		mountComponent(NotificationPanel);
		flushSync();
		await settle();

		const body = document.body;
		expect(body.querySelectorAll('[data-note-notification-icon]')).toHaveLength(3);
		expect(body.querySelector('[data-note-notification-scope]')?.textContent).toBe('gen 7f3a9c · Claude Desktop');
		const link = Array.from(body.querySelectorAll('a')).find((a) => a.textContent?.trim() === 'Open note') as HTMLAnchorElement;
		expect(link.getAttribute('href')).toBe('/history?generation=7f3a9c1234&note=n1');
		expect(body.querySelector('[data-notes-footer]')?.textContent).toContain('From your MCP clients');
	});

	it('leaves out the footer when there are no note notifications', async () => {
		notifications.add(makeNotification({ id: 'plain', category: 'generation' }));
		notifications.openPanel();
		mountComponent(NotificationPanel);
		flushSync();
		await settle();
		expect(document.body.querySelector('[data-notes-footer]')).toBeNull();
		expect(document.body.querySelector('[data-note-notification-icon]')).toBeNull();
	});
});

describe('NotificationPanel', () => {
	it('groups items into Today/Yesterday/Earlier and renders a filter chip per category', async () => {
		const startOfToday = new Date();
		startOfToday.setHours(0, 0, 0, 0);

		notifications.add(
			makeNotification({
				id: 'today',
				category: 'generation',
				created_at: new Date(startOfToday.getTime() + 60_000).toISOString()
			})
		);
		notifications.add(
			makeNotification({
				id: 'yesterday',
				category: 'system',
				created_at: new Date(startOfToday.getTime() - 60_000).toISOString()
			})
		);
		notifications.add(
			makeNotification({
				id: 'earlier',
				category: 'inspirations',
				created_at: new Date(startOfToday.getTime() - 10 * 86_400_000).toISOString()
			})
		);
		notifications.openPanel();

		mountComponent(NotificationPanel);
		flushSync();
		await settle();
		await settle();

		const dayLabels = Array.from(document.body.querySelectorAll('div.font-mono.text-2xs.uppercase')).map((el) =>
			el.textContent?.trim()
		);
		expect(dayLabels).toEqual(['Today', 'Yesterday', 'Earlier']);

		const chips = document.body.querySelectorAll('[role="group"][aria-label="Filter by kind"] button');
		expect(Array.from(chips).map((c) => c.textContent?.trim())).toEqual([
			'All',
			'Generation',
			'System',
			'Inspirations'
		]);
	});

	it('shows the dot-grid empty state and no filter row when there are no items', async () => {
		notifications.openPanel();

		mountComponent(NotificationPanel);
		flushSync();
		await settle();

		expect(document.body.textContent).toContain("You're all caught up");
		expect(document.body.querySelector('[role="group"][aria-label="Filter by kind"]')).toBeNull();
	});
});

describe('Sidebar bell trigger', () => {
	it('shows no badge when idle', async () => {
		const { target } = mountComponent(Sidebar);
		flushSync();
		await settle();

		const bell = target.querySelector('[aria-label="Notifications"]');
		expect(bell).not.toBeNull();
		expect(bell?.querySelector('span[aria-hidden="true"]')).toBeNull();
	});

	it('shows the numeral count once unreadCount is known', async () => {
		notifications.add(makeNotification({ id: 'unread-1' }));

		const { target } = mountComponent(Sidebar);
		flushSync();
		await settle();

		const bell = target.querySelector('[aria-label="Notifications, unread"]');
		expect(bell).not.toBeNull();
		expect(bell?.querySelector('span[aria-hidden="true"]')?.textContent?.trim()).toBe('1');
	});
});
