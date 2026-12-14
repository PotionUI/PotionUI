export interface VectorFileLike {
	current_vector?: string | null;
	vector_metadata?: { filename?: string | null } | null;
	url?: string | null;
	originalUrl?: string | null;
	file_path?: string | null;
	vector_name?: string | null;
}

function basename(path: string | null | undefined): string | null {
	if (typeof path !== 'string' || !path) return null;
	const name = path.split(/[?#]/)[0].split('/').pop();
	return name || null;
}

export function resolveVectorUrl(file: VectorFileLike | null | undefined): string | null {
	if (!file) return null;
	return file.current_vector || file.originalUrl || file.url || null;
}

export function resolveVectorName(file: VectorFileLike | null | undefined): string | null {
	return (
		file?.vector_metadata?.filename ??
		file?.vector_name ??
		basename(file?.file_path) ??
		basename(resolveVectorUrl(file))
	);
}
