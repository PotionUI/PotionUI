// @vitest-environment jsdom
import { describe, it, expect, afterEach, vi } from 'vitest';
import { mount, unmount, flushSync } from 'svelte';

const { default: RichSelect } = await import('$lib/components/ui/RichSelect.svelte');

const options = [
	{ value: '', label: 'Automatic', detail: 'Picks the best-stocked data center' },
	{
		value: 'a',
		label: 'RTX 4090',
		detail: 'In 2 data centers',
		badges: [
			{ label: '24 GB', tone: 'neutral' },
			{ label: 'High stock', tone: 'success' }
		]
	},
	{ value: 'b', label: 'H100', badges: [{ label: 'Low stock', tone: 'nonsense' }] }
];

let component: ReturnType<typeof mount> | undefined;
let target: HTMLDivElement;

function render(props: Record<string, unknown> = {}) {
	target = document.createElement('div');
	document.body.appendChild(target);
	const onchange = vi.fn();
	component = mount(RichSelect as never, {
		target,
		props: { id: 'rs', options, value: 'a', onchange, ...props }
	});
	flushSync();
	return { onchange, trigger: () => target.querySelector<HTMLButtonElement>('#rs')! };
}

const listbox = () => document.querySelector('[role="listbox"]');
const optionEls = () => Array.from(document.querySelectorAll<HTMLElement>('[role="option"]'));

function key(el: HTMLElement, k: string) {
	el.dispatchEvent(new KeyboardEvent('keydown', { key: k, bubbles: true, cancelable: true }));
	flushSync();
}

afterEach(() => {
	if (component) unmount(component);
	component = undefined;
	document.body.innerHTML = '';
});

describe('RichSelect', () => {
	it('shows the selected label and its badges in the trigger', () => {
		const { trigger } = render();
		expect(trigger().textContent).toContain('RTX 4090');
		expect(trigger().textContent).toContain('24 GB');
		expect(trigger().textContent).toContain('High stock');
		expect(listbox()).toBeNull();
	});

	it('lists label, detail and badges for every option once opened', () => {
		const { trigger } = render();
		trigger().click();
		flushSync();
		const els = optionEls();
		expect(els).toHaveLength(3);
		expect(els[1].textContent).toContain('In 2 data centers');
		expect(els[1].textContent).toContain('24 GB');
		expect(els[1].getAttribute('aria-selected')).toBe('true');
		expect(els[0].getAttribute('aria-selected')).toBe('false');
	});

	it('renders an option without badges or detail as plain text', () => {
		const { trigger } = render({ options: [{ value: 'x', label: 'Only label' }], value: 'x' });
		expect(trigger().textContent?.trim()).toBe('Only label');
		trigger().click();
		flushSync();
		expect(optionEls()[0].querySelectorAll('.rounded')).toHaveLength(0);
		expect(optionEls()[0].textContent?.trim()).toBe('Only label');
	});

	it('falls back to the neutral tone for an unknown badge tone', () => {
		const { trigger } = render({ value: 'b' });
		const badge = trigger().querySelector('span.rounded')!;
		expect(badge.className).toContain('text-fg-muted');
	});

	it('picks an option by click and reports it', () => {
		const { trigger, onchange } = render();
		trigger().click();
		flushSync();
		optionEls()[2].click();
		flushSync();
		expect(onchange).toHaveBeenCalledWith('b');
		expect(listbox()).toBeNull();
	});

	it('navigates with the keyboard and selects with Enter', () => {
		const { trigger, onchange } = render();
		key(trigger(), 'ArrowDown');
		expect(listbox()).not.toBeNull();
		expect(trigger().getAttribute('aria-activedescendant')).toBe('rs-option-1');
		key(trigger(), 'ArrowDown');
		expect(trigger().getAttribute('aria-activedescendant')).toBe('rs-option-2');
		key(trigger(), 'ArrowDown');
		expect(trigger().getAttribute('aria-activedescendant')).toBe('rs-option-0');
		key(trigger(), 'End');
		key(trigger(), 'Enter');
		expect(onchange).toHaveBeenCalledWith('b');
		expect(listbox()).toBeNull();
	});

	it('closes on Escape without picking', () => {
		const { trigger, onchange } = render();
		key(trigger(), 'ArrowDown');
		key(trigger(), 'Escape');
		expect(listbox()).toBeNull();
		expect(onchange).not.toHaveBeenCalled();
	});

	it('does not report re-picking the current value', () => {
		const { trigger, onchange } = render();
		trigger().click();
		flushSync();
		optionEls()[1].click();
		expect(onchange).not.toHaveBeenCalled();
	});

	it('is disabled and shows the empty label with no options', () => {
		const { trigger } = render({ options: [], value: '' });
		expect(trigger().disabled).toBe(true);
		expect(trigger().textContent).toContain('No options available');
		trigger().click();
		flushSync();
		expect(listbox()).toBeNull();
	});

	it('does not open while disabled', () => {
		const { trigger } = render({ disabled: true });
		key(trigger(), 'ArrowDown');
		expect(listbox()).toBeNull();
	});

	it('shows the placeholder when the value matches no option', () => {
		const { trigger } = render({ value: 'zzz' });
		expect(trigger().textContent).toContain('Select…');
	});
});
