import { createRoot } from 'react-dom/client';
import LabelWorkbench from '../components/label-workbench';

// Exercise the real editor, selection, dirty state, and save path together.
document.head.insertAdjacentHTML(
  'beforeend',
  `<style>
    :root { --champagne: #c7ac78; --ivory: #fff; --ink: #101820;
      --foreground: #eee; --muted-foreground: #aaa; --border: #445; }
    * { box-sizing: border-box; }
    body { margin: 0; background: #101820; }
    .label-workbench { height: 100vh; }
  </style>`,
);
createRoot(document.getElementById('root')!).render(<LabelWorkbench />);
