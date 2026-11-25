import { describe, it, expect } from 'vitest';
import { noteNotificationIcon, noteNotificationScope } from './notification';

describe('note notifications', () => {
	it('maps the three note types to icons and ignores others', () => {
		expect(noteNotificationIcon('note.reply')).toBe('chat');
		expect(noteNotificationIcon('note.resolved')).toBe('check');
		expect(noteNotificationIcon('note.flagged')).toBe('plug');
		expect(noteNotificationIcon('generation.failed')).toBeNull();
		expect(noteNotificationIcon(undefined)).toBeNull();
	});

	it('describes the subject and the client', () => {
		expect(noteNotificationScope({ generation_id: '7f3a9c1234', client: 'Claude Desktop' })).toBe('gen 7f3a9c · Claude Desktop');
		expect(noteNotificationScope({ library_item_id: 'abcdef1234' })).toBe('library abcdef');
		expect(noteNotificationScope({})).toBeNull();
		expect(noteNotificationScope(null)).toBeNull();
	});
});
