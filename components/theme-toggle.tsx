'use client';
import { useEffect, useSyncExternalStore } from 'react';
import { Moon, Sun } from 'lucide-react';
import StudioButton from './studio-button';

const storageKey = 'inspectflow-theme';
const changeEvent = 'inspectflow-theme-change';
let fallbackTheme: 'dark' | 'light' = 'dark';

function getTheme(): 'dark' | 'light' {
  try {
    return localStorage.getItem(storageKey) === 'light' ? 'light' : 'dark';
  } catch {
    return fallbackTheme;
  }
}

function subscribe(callback: () => void) {
  window.addEventListener('storage', callback);
  window.addEventListener(changeEvent, callback);
  return () => {
    window.removeEventListener('storage', callback);
    window.removeEventListener(changeEvent, callback);
  };
}

export default function ThemeToggle() {
  const theme = useSyncExternalStore(subscribe, getTheme, () => 'dark');
  useEffect(() => {
    document.documentElement.classList.toggle('dark', theme === 'dark');
    document.documentElement.classList.toggle('light', theme === 'light');
  }, [theme]);

  const label = theme === 'dark' ? '切換淺色主題' : '切換深色主題';
  // Both icons stay mounted so CSS can cross-fade them with the theme class.
  return (
    <StudioButton
      className="theme-toggle"
      aria-label={label}
      title={label}
      onClick={() => {
        const next = theme === 'dark' ? 'light' : 'dark';
        fallbackTheme = next;
        try {
          localStorage.setItem(storageKey, next);
        } catch {
          // Theme switching still works when browser storage is unavailable.
        }
        window.dispatchEvent(new Event(changeEvent));
      }}
    >
      <Sun className="theme-icon-sun" size={16} aria-hidden />
      <Moon className="theme-icon-moon" size={16} aria-hidden />
    </StudioButton>
  );
}
