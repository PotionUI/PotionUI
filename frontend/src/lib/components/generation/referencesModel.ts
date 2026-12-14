import type { GenerationReference } from '$lib/types/generation';

export interface ReferenceGroup {
	field: string;
	label: string;
	items: GenerationReference[];
}

export function groupReferences(references: GenerationReference[] | null | undefined): ReferenceGroup[] {
	const groups = new Map<string, ReferenceGroup>();
	for (const reference of references ?? []) {
		const existing = groups.get(reference.field);
		if (existing) existing.items.push(reference);
		else groups.set(reference.field, { field: reference.field, label: reference.label || reference.field, items: [reference] });
	}
	return [...groups.values()];
}

export function referenceThumbUrl(reference: GenerationReference): string {
	if (reference.kind !== 'image' || !reference.url.startsWith('/api/media/')) return reference.url;
	return `${reference.url}${reference.url.includes('?') ? '&' : '?'}size=medium`;
}

export function referenceCaption(reference: GenerationReference): string {
	return reference.caption || reference.name;
}
