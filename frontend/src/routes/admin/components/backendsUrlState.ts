import { CATALOG_FILTER_PARAMS } from './cloudCatalog';
import type { BackendLibrarySection } from './backends/backendsLibrarySections';

const BACKEND_PARAM = 'backend';
const VIEW_PARAM = 'view';
const CATALOG_VIEW = 'catalog';
const ADD_PARAM = 'add';

export interface BackendsUrlState {
	backendId: string | null;
	view: string | null;
}

/** Read the selected backend and detail tab out of the Backends tab's own
 * query params. `view` is returned as-is (unvalidated) - whether it names a
 * real tab on the selected backend's driver is checked against
 * `isBackendDetailTab` by the caller, once the driver is known. */
export function readBackendsUrlState(searchParams: URLSearchParams): BackendsUrlState {
	return {
		backendId: searchParams.get(BACKEND_PARAM),
		view: searchParams.get(VIEW_PARAM)
	};
}

/** Write `state` onto `url`'s query params, returning a new URL. A null
 * `backendId` (nothing selected) or a `view` of 'overview' (the default) is
 * removed rather than written, so an idle Backends tab keeps a clean URL. */
export function writeBackendsUrlState(url: URL, state: BackendsUrlState): URL {
	const next = new URL(url);
	next.searchParams.delete(ADD_PARAM);
	const previousBackendId = url.searchParams.get(BACKEND_PARAM);
	if (state.backendId) {
		next.searchParams.set(BACKEND_PARAM, state.backendId);
	} else {
		next.searchParams.delete(BACKEND_PARAM);
	}
	if (state.view && state.view !== 'overview') {
		next.searchParams.set(VIEW_PARAM, state.view);
	} else {
		next.searchParams.delete(VIEW_PARAM);
	}
	if (state.view !== CATALOG_VIEW || previousBackendId !== state.backendId) {
		for (const param of CATALOG_FILTER_PARAMS) next.searchParams.delete(param);
	}
	return next;
}

export function readAddBackendDriver(searchParams: URLSearchParams): string | null {
	return searchParams.get(ADD_PARAM) || null;
}

const SECTION_PARAM = 'section';

export function readBackendsSection(searchParams: URLSearchParams): BackendLibrarySection {
	return searchParams.get(SECTION_PARAM) === 'packages' ? 'packages' : 'all';
}

export function writeBackendsSection(url: URL, section: BackendLibrarySection): URL {
	const next = new URL(url);
	if (section === 'all') next.searchParams.delete(SECTION_PARAM);
	else next.searchParams.set(SECTION_PARAM, section);
	next.searchParams.delete(PACKAGE_PARAM);
	return next;
}

const PACKAGE_PARAM = 'package';
export const NEW_PACKAGE_ID = 'new';

export function readPackageParam(searchParams: URLSearchParams): string | null {
	return searchParams.get(PACKAGE_PARAM) || null;
}

export function writePackageParam(url: URL, packageId: string | null): URL {
	const next = new URL(url);
	if (packageId) next.searchParams.set(PACKAGE_PARAM, packageId);
	else next.searchParams.delete(PACKAGE_PARAM);
	return next;
}

export function packagesSectionHref(pathname: string): string {
	return `${pathname}?${new URLSearchParams({ tab: 'backends', [SECTION_PARAM]: 'packages' }).toString()}`;
}
