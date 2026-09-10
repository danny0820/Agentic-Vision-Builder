import type { Metadata } from 'next';
import './globals.css';

export const metadata: Metadata = {
  title: 'InspectFlow AI｜瑕疵檢測工作站',
  description: '本機視覺化流程、資料標記與瑕疵檢測門檻校準',
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="zh-Hant" className="dark">
      <body>{children}</body>
    </html>
  );
}
