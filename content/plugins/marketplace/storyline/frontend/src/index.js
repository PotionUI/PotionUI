import StorylinePage from './StorylinePage.svelte';
import { mount, unmount } from 'svelte';

export { StorylinePage as default };

export function mountPlugin(target, props) {
	return mount(StorylinePage, { target, props });
}

export function unmountPlugin(instance) {
	unmount(instance);
}
