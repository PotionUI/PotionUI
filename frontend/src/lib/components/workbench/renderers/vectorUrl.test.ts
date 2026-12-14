import { describe, it, expect } from 'vitest';
import { resolveVectorName, resolveVectorUrl } from './vectorUrl';

describe('resolveVectorUrl', () => {
	it('prefers current_vector, the live-generation field', () => {
		expect(resolveVectorUrl({ current_vector: '/api/media/g/a.svg', url: '/api/media/g/b.svg' })).toBe(
			'/api/media/g/a.svg'
		);
	});

	it('falls back to originalUrl over url for a gallery-item shape', () => {
		expect(resolveVectorUrl({ originalUrl: '/api/media/g/orig.svg', url: '/api/media/g/thumb.svg' })).toBe(
			'/api/media/g/orig.svg'
		);
	});

	it('falls back to url when nothing else is present', () => {
		expect(resolveVectorUrl({ url: '/api/media/g/only.svg' })).toBe('/api/media/g/only.svg');
	});

	it('returns null when the file has no resolvable URL', () => {
		expect(resolveVectorUrl({})).toBeNull();
		expect(resolveVectorUrl({ current_vector: '', url: '' })).toBeNull();
		expect(resolveVectorUrl(null)).toBeNull();
		expect(resolveVectorUrl(undefined)).toBeNull();
	});
});

describe('resolveVectorName', () => {
	it('reads the nested filename of a live generation before the flat name', () => {
		expect(resolveVectorName({ vector_metadata: { filename: 'a.svg' }, vector_name: 'b.svg' })).toBe('a.svg');
		expect(resolveVectorName({ url: '/api/media/g/c.svg', vector_name: 'b.svg' })).toBe('b.svg');
	});

	it('falls back to the file_path basename for a history row', () => {
		expect(resolveVectorName({ file_path: 'generations/g/0001_x.svg' })).toBe('0001_x.svg');
	});

	it('falls back to the URL basename without its query', () => {
		expect(resolveVectorName({ url: '/api/media/generations/g/c.svg?v=2' })).toBe('c.svg');
	});

	it('returns null for a file with no name', () => {
		expect(resolveVectorName({})).toBeNull();
		expect(resolveVectorName(null)).toBeNull();
	});
});
