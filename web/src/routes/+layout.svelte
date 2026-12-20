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

<header class="bar">
  <div class="brand-group">
    <a class="wordmark" href="https://mooofna.github.io/">Maurice Heide</a>
    <span class="sep" aria-hidden="true">/</span>
    <a class="project-name" href={resolve('/')}>MuCoDi Chest CT</a>
  </div>
  <nav aria-label="Main">
    <a href={resolve('/')} aria-current={current('/') ? 'page' : undefined}>Demo</a>
    <a href={resolve('/race')} aria-current={current('/race') ? 'page' : undefined}>CPU race</a>
    <a href={THESIS_PDF}>Thesis PDF</a>
    <a href="https://github.com/mooofna/mucodi-radiology">Code</a>
    <ThemeToggle />
  </nav>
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
  .bar {
    position: sticky;
    top: 0;
    z-index: 50;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
    min-height: var(--header-height, 54px);
    padding: 0 var(--header-gutter, clamp(1rem, 2.5vw, 1.75rem));
    background: var(--bg);
    color: var(--fg);
    border-bottom: 1px solid var(--rule);
  }

  .brand-group {
    display: flex;
    align-items: baseline;
    gap: 0.65rem;
    min-width: 0;
  }

  .wordmark {
    font-family: var(--font-sans);
    font-size: 0.84375rem;
    font-weight: 500;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--muted);
    text-decoration: none;
    white-space: nowrap;
    transition: color 160ms ease;
    view-transition-name: site-wordmark;
  }

  .wordmark:hover {
    color: var(--fg);
  }

  .sep {
    color: var(--rule-hover);
    font-size: var(--header-link-size, 0.90625rem);
    user-select: none;
  }

  .project-name {
    font-family: var(--font-serif);
    font-size: 1.06rem;
    font-weight: 500;
    color: var(--fg);
    text-decoration: none;
    white-space: nowrap;
    letter-spacing: -0.01em;
  }

  .project-name:hover {
    color: var(--accent);
  }

  nav {
    display: flex;
    align-items: center;
    gap: var(--header-nav-gap, clamp(0.9rem, 0.55rem + 1.2vw, 1.65rem));
  }

  nav a {
    font-family: var(--font-sans);
    color: var(--fg-secondary);
    text-decoration: none;
    font-size: var(--header-link-size, 0.90625rem);
    font-weight: 400;
    letter-spacing: -0.01em;
    white-space: nowrap;
    padding: 0.25rem 0;
    transition: color 160ms ease;
  }

  nav a:hover {
    color: var(--fg);
    text-decoration-line: underline;
    text-decoration-thickness: 1px;
    text-underline-offset: 0.22em;
    text-decoration-color: color-mix(in srgb, var(--accent) 55%, transparent);
  }

  nav a[aria-current='page'] {
    color: var(--fg);
    text-decoration-line: underline;
    text-decoration-thickness: 1px;
    text-underline-offset: 0.22em;
    text-decoration-color: var(--accent);
  }

  main.workspace {
    height: calc(100dvh - var(--bar-height));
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

  @media (max-width: 760px) {
    .bar {
      flex-wrap: wrap;
      padding-block: 0.5rem;
      gap: 0.35rem 1rem;
    }

    nav {
      width: 100%;
      overflow-x: auto;
      scrollbar-width: none;
    }

    main.workspace {
      height: auto;
    }
  }
</style>
