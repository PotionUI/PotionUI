import { describe, it, expect } from 'vitest';
import { MODAL_SIZE_CLASSES } from './modalSizes';

describe('MODAL_SIZE_CLASSES', () => {
	it('keeps sm and md fixed', () => {
		expect(MODAL_SIZE_CLASSES.sm).toBe('md:max-w-sm md:w-full');
		expect(MODAL_SIZE_CLASSES.md).toBe('md:max-w-lg md:w-full');
	});

	it('widens lg and xl at 2xl and ultrawide', () => {
		expect(MODAL_SIZE_CLASSES.lg).toContain('md:max-w-3xl');
		expect(MODAL_SIZE_CLASSES.lg).toContain('2xl:max-w-5xl');
		expect(MODAL_SIZE_CLASSES.lg).toContain('min-[2200px]:max-w-6xl');
		expect(MODAL_SIZE_CLASSES.xl).toContain('md:max-w-5xl');
		expect(MODAL_SIZE_CLASSES.xl).toContain('2xl:max-w-7xl');
		expect(MODAL_SIZE_CLASSES.xl).toContain('min-[2200px]:max-w-[96rem]');
	});

	it('never widens below md', () => {
		for (const cls of Object.values(MODAL_SIZE_CLASSES)) {
			for (const token of cls.split(' ')) {
				expect(token).toMatch(/^(md|2xl|min-\[2200px\]):|^$/);
			}
		}
	});
});
