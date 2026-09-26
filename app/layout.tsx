import type { Metadata } from 'next';
import './globals.css';
import './styles/base.css';
import './styles/motion.css';
import './styles/controls.css';
import './styles/surfaces.css';
import './styles/shell.css';
import './styles/flow.css';
import './styles/calibration.css';
import './styles/operations.css';

export const metadata: Metadata = {
  title: 'Agentic Vision Builder',
  description: '本機視覺化流程、資料標記與瑕疵檢測門檻校準',
};

// Apply the stored theme before first paint so light mode never flashes dark.
const themeScript = `try{if(localStorage.getItem('inspectflow-theme')==='light'){var c=document.documentElement.classList;c.remove('dark');c.add('light')}}catch(e){}`;

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="zh-Hant" className="dark" suppressHydrationWarning>
      <head>
        <script dangerouslySetInnerHTML={{ __html: themeScript }} />
      </head>
      <body>{children}</body>
    </html>
  );
}
