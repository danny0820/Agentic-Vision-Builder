import { installFrameResizeObserver } from './lib/frame-resize-observer';

// Run before hydration so React Flow and Base UI also use deferred delivery.
// Deferring only our image hook leaves their synchronous observers unchanged.
installFrameResizeObserver();
