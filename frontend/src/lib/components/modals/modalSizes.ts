export type ModalSize = 'sm' | 'md' | 'lg' | 'xl' | 'full';

export const MODAL_SIZE_CLASSES: Record<ModalSize, string> = {
	sm: 'md:max-w-sm md:w-full',
	md: 'md:max-w-lg md:w-full',
	lg: 'md:max-w-3xl 2xl:max-w-5xl min-[2200px]:max-w-6xl md:w-full',
	xl: 'md:max-w-5xl 2xl:max-w-7xl min-[2200px]:max-w-[96rem] md:w-full',
	full: 'md:w-[90vw] md:h-[90vh]'
};
