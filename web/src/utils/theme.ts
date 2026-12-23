const cache = new Map<string, string>();

/** Canvas can't use Tailwind classes, so it reads the same colors from the theme. */
export function themeColor(name: string): string {
  let value = cache.get(name);
  if (!value) {
    value = getComputedStyle(document.documentElement).getPropertyValue(`--color-${name}`).trim();
    if (value) cache.set(name, value);
  }
  return value || '#000';
}
