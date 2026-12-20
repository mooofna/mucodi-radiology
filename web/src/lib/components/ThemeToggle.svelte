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
  {#if theme === 'dark'}
    <svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true"
      ><circle cx="12" cy="12" r="4.2" fill="currentColor" /><g
        stroke="currentColor"
        stroke-width="1.8"
        stroke-linecap="round"
        ><path
          d="M12 2.5v2M12 19.5v2M2.5 12h2M19.5 12h2M5.2 5.2l1.4 1.4M17.4 17.4l1.4 1.4M5.2 18.8l1.4-1.4M17.4 6.6l1.4-1.4"
        /></g
      ></svg
    >
  {:else}
    <svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true"
      ><path d="M20 14.5A8 8 0 1 1 9.5 4a6.5 6.5 0 0 0 10.5 10.5z" fill="currentColor" /></svg
    >
  {/if}
</button>

<style>
  .toggle {
    display: inline-grid;
    place-items: center;
    width: 30px;
    height: 30px;
    padding: 0;
    border-radius: 50%;
    border: 0;
    background: transparent;
    color: var(--muted);
    cursor: pointer;
    flex-shrink: 0;
    transition:
      color 150ms ease,
      background-color 150ms ease;
    view-transition-name: site-theme-toggle;
  }

  .toggle:hover {
    color: var(--fg);
    background: var(--hover-bg);
  }
</style>
