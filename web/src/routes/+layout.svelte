<script lang="ts">
  import '../app.css';
  import { resolve } from '$app/paths';
  import { page } from '$app/state';
  import ThemeToggle from '#lib/components/ThemeToggle.svelte';

  let { children } = $props();

  const THESIS_PDF =
    'https://github.com/mooofna/mucodi-radiology/blob/main/docs/thesis/Heide_2026_Bachelor_Thesis.pdf';

  const current = (route: string) =>
    route === '/'
      ? page.route.id === '/' || page.route.id === '/reading-room'
      : page.route.id === route;

  const workspace = $derived(page.route.id === '/' || page.route.id === '/reading-room');
</script>

<svelte:head>
  <title>MuCoDi Chest CT</title>
  <meta
    name="description"
    content="Interactive browser demo of 14 distilled 3D chest CT encoders running locally on your CPU with stage feature-map inspection."
  />
</svelte:head>

<header class="mh-header has-project">
  <div class="mh-bar">
    <div class="mh-brand">
      <a class="mh-wordmark" href="https://mooofna.github.io/">Maurice Heide</a>
      <span class="mh-sep" aria-hidden="true">/</span>
      <a class="mh-project" href={resolve('/')}>MuCoDi Chest CT</a>
    </div>
    <nav class="mh-nav" aria-label="Main">
      <a href={resolve('/')} aria-current={current('/') ? 'page' : undefined}>Demo</a>
      <a href={resolve('/race')} aria-current={current('/race') ? 'page' : undefined}>CPU race</a>
      <a href={THESIS_PDF}>Thesis PDF</a>
      <a href="https://github.com/mooofna/mucodi-radiology">Code</a>
      <ThemeToggle />
    </nav>
  </div>
</header>

<main class:workspace>
  {@render children()}
</main>

{#if !workspace}
  <footer class="foot">
    <div class="foot-inner">
      <p>Bachelor thesis, TU Dresden, 2026.</p>
      <p class="foot-links">
        <a href={THESIS_PDF}>Thesis PDF</a>
        <a href="https://github.com/mooofna/mucodi-radiology">Code</a>
        <a href="https://mooofna.github.io/">Maurice Heide</a>
      </p>
    </div>
  </footer>
{/if}

<style>
  main.workspace {
    height: calc(100dvh - 55px);
  }

  .foot {
    border-top: 1px solid var(--rule);
    margin-top: var(--space-5);
  }

  .foot-inner {
    max-width: var(--page);
    margin: 0 auto;
    padding: var(--space-3) var(--gutter) var(--space-4);
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    gap: var(--space-1) var(--space-4);
    font-size: var(--text-xs);
    color: var(--muted);
  }

  .foot-inner p {
    margin: 0;
  }

  .foot-links {
    display: flex;
    gap: var(--space-2);
  }

  .foot-links a {
    color: var(--muted);
  }

  .foot-links a:hover {
    color: var(--accent);
  }

  @media (max-width: 820px) {
    main.workspace {
      height: auto;
    }
  }
</style>
