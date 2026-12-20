<script lang="ts">
  import { onMount } from 'svelte';

  type Theme = 'light' | 'dark';
  let theme = $state<Theme>('light');

  function systemTheme(): Theme {
    return window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
  }

  onMount(() => {
    const stored = document.documentElement.dataset.theme as Theme | undefined;
    theme = stored ?? systemTheme();
    const media = window.matchMedia('(prefers-color-scheme: dark)');
    const onChange = () => {
      if (!document.documentElement.dataset.theme) theme = systemTheme();
    };
    media.addEventListener('change', onChange);
    return () => media.removeEventListener('change', onChange);
  });

  function toggle() {
    theme = theme === 'dark' ? 'light' : 'dark';
    document.documentElement.dataset.theme = theme;
    try {
      localStorage.setItem('theme', theme);
    } catch {
      // Private mode: the choice lasts for this page only.
    }
    window.dispatchEvent(new CustomEvent('themechange', { detail: theme }));
  }

  const next = $derived(theme === 'dark' ? 'light' : 'dark');
</script>

<button class="toggle" type="button" onclick={toggle} aria-label={`Switch to the ${next} theme`}>
  {next === 'dark' ? 'Dark' : 'Light'}
</button>

<style>
  .toggle {
    border: 0;
    background: none;
    padding: 0.25rem 0;
    font-family: var(--font-sans);
    font-size: var(--text-sm);
    font-weight: 400;
    color: var(--muted);
    cursor: pointer;
  }

  .toggle:hover {
    background: none;
    color: var(--fg);
  }
</style>
