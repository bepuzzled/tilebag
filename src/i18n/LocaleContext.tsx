import { createContext, ReactNode, useCallback, useContext, useEffect, useMemo, useState } from 'react';
import { Locale, TranslationDict, TRANSLATIONS } from './translations';

interface LocaleContextValue {
  locale: Locale;
  setLocale: (next: Locale) => void;
  toggleLocale: () => void;
  t: TranslationDict;
}

const LocaleContext = createContext<LocaleContextValue | null>(null);

interface LocaleProviderProps {
  initialLocale?: Locale;
  onLocaleChange?: (locale: Locale) => void;
  children: ReactNode;
}

export function LocaleProvider({
  initialLocale = 'en',
  onLocaleChange,
  children,
}: LocaleProviderProps) {
  const [locale, setLocaleState] = useState<Locale>(initialLocale);

  useEffect(() => {
    document.documentElement.lang = locale;
  }, [locale]);

  const setLocale = useCallback(
    (next: Locale) => {
      setLocaleState(next);
      onLocaleChange?.(next);
    },
    [onLocaleChange]
  );

  const toggleLocale = useCallback(() => {
    setLocaleState((prev) => {
      const next: Locale = prev === 'en' ? 'fr' : 'en';
      onLocaleChange?.(next);
      return next;
    });
  }, [onLocaleChange]);

  const value = useMemo<LocaleContextValue>(
    () => ({
      locale,
      setLocale,
      toggleLocale,
      t: TRANSLATIONS[locale],
    }),
    [locale, setLocale, toggleLocale]
  );

  return <LocaleContext.Provider value={value}>{children}</LocaleContext.Provider>;
}

export function useLocale(): LocaleContextValue {
  const ctx = useContext(LocaleContext);
  if (!ctx) {
    throw new Error('useLocale must be used inside LocaleProvider');
  }
  return ctx;
}

interface LanguageToggleProps {
  className?: string;
}

export function LanguageToggle({ className = '' }: LanguageToggleProps) {
  const { locale, setLocale, t } = useLocale();

  return (
    <div
      role="group"
      aria-label={t.localeToggleAria}
      className={`inline-flex items-center rounded-md border border-white/15 bg-[#141a1e]/90 p-0.5 text-[11px] font-mono shrink-0 ${className}`}
    >
      <button
        type="button"
        onClick={(e) => {
          e.currentTarget.blur();
          setLocale('en');
        }}
        aria-pressed={locale === 'en'}
        className={`px-2 py-0.5 rounded-[4px] font-semibold transition-colors cursor-pointer ${
          locale === 'en'
            ? 'bg-[#c9a14a] text-[#141a1e]'
            : 'text-[#9da8b0] hover:text-white'
        }`}
      >
        EN
      </button>
      <button
        type="button"
        onClick={(e) => {
          e.currentTarget.blur();
          setLocale('fr');
        }}
        aria-pressed={locale === 'fr'}
        className={`px-2 py-0.5 rounded-[4px] font-semibold transition-colors cursor-pointer ${
          locale === 'fr'
            ? 'bg-[#c9a14a] text-[#141a1e]'
            : 'text-[#9da8b0] hover:text-white'
        }`}
      >
        FR
      </button>
    </div>
  );
}
