const ICONS: Record<string, string> = {
	'note.reply': 'chat',
	'note.resolved': 'check',
	'note.flagged': 'plug'
};

export function noteNotificationIcon(type: unknown): string | null {
	return typeof type === 'string' ? (ICONS[type] ?? null) : null;
}

export function noteNotificationScope(metadata: Record<string, unknown> | null | undefined): string | null {
	if (!metadata) return null;
	const generationId = typeof metadata.generation_id === 'string' ? metadata.generation_id : null;
	const itemId = typeof metadata.library_item_id === 'string' ? metadata.library_item_id : null;
	const client = typeof metadata.client === 'string' && metadata.client.trim() ? metadata.client.trim() : null;
	const subject = generationId ? `gen ${generationId.slice(0, 6)}` : itemId ? `library ${itemId.slice(0, 6)}` : null;
	const parts = [subject, client].filter((part): part is string => !!part);
	return parts.length > 0 ? parts.join(' · ') : null;
}
