// RELP Thermal Analysis — Service Worker
// Estratégia: cache-first para todos os recursos.
// Na primeira carga online, recursos locais são pré-cacheados (install) e recursos
// CDN (stlite, Pyodide 0.25.2, wheels do PyPI) são cacheados conforme são buscados
// pelo fetch handler. A partir da segunda carga, tudo vem do cache → offline total.

const CACHE_NAME = 'relp-v2';

// Arquivos locais pré-cacheados no install (sempre disponíveis no servidor).
const PRECACHE = [
  './',
  './index.html',
  './manifest.json',
  './app_offline.py',

  // Imagem de fundo (servida pelo Streamlit como app/static/)
  './app/static/brain-bg.jpg',

  // Assets
  './assets/palettes/visionfy_palettes.json',
  './assets/palettes/palette_visibility.json',
  './assets/montserrat.css',
  './assets/relp_white.png',
  './assets/Instituto.png',
  './assets/relp_color.png',
  './assets/fonts/DejaVuSans.ttf',
  './assets/fonts/DejaVuSans-Bold.ttf',

  // flyr (31 arquivos Python puros)
  './flyr/__init__.py',
  './flyr/camera_metadata.py',
  './flyr/dtypes.py',
  './flyr/edges.py',
  './flyr/embedded_image.py',
  './flyr/flyr.py',
  './flyr/measurement_info.py',
  './flyr/normalization.py',
  './flyr/palette_info.py',
  './flyr/picture_in_picture.py',
  './flyr/records.py',
  './flyr/thermal.py',
  './flyr/thermogram.py',
  './flyr/msx/__init__.py',
  './flyr/msx/algorithms.py',
  './flyr/msx/estimator.py',
  './flyr/palettes/__init__.py',
  './flyr/palettes/cividis.py',
  './flyr/palettes/copper.py',
  './flyr/palettes/embedded.py',
  './flyr/palettes/gist_earth.py',
  './flyr/palettes/gist_rainbow.py',
  './flyr/palettes/hot.py',
  './flyr/palettes/inferno.py',
  './flyr/palettes/jet.py',
  './flyr/palettes/magma.py',
  './flyr/palettes/ocean.py',
  './flyr/palettes/plasma.py',
  './flyr/palettes/rainbow.py',
  './flyr/palettes/terrain.py',
  './flyr/palettes/turbo.py',
  './flyr/palettes/viridis.py',
];

// ── Install: pré-cacheia todos os arquivos locais ─────────────────────────────
self.addEventListener('install', event => {
  event.waitUntil(
    caches.open(CACHE_NAME)
      .then(cache => cache.addAll(PRECACHE))
      .then(() => self.skipWaiting())  // ativa imediatamente sem esperar reload
  );
});

// ── Activate: remove caches de versões anteriores ────────────────────────────
self.addEventListener('activate', event => {
  event.waitUntil(
    caches.keys()
      .then(keys => Promise.all(
        keys.filter(k => k !== CACHE_NAME).map(k => caches.delete(k))
      ))
      .then(() => self.clients.claim())  // controla a aba atual sem esperar reload
  );
});

// ── Fetch: cache-first com caching dinâmico de CDN ───────────────────────────
// Cobre: stlite.js, Pyodide 0.25.2 (pyodide.js + .asm.wasm + wheels pré-compilados),
// wheels do PyPI (fpdf2 e deps via files.pythonhosted.org).
self.addEventListener('fetch', event => {
  const url = event.request.url;

  // Ignorar: não-GET, protocolos especiais, WebSocket upgrades
  if (event.request.method !== 'GET') return;
  if (!url.startsWith('http')) return;

  event.respondWith(
    caches.match(event.request).then(cached => {
      // Cache hit → retorna sem tocar a rede
      if (cached) return cached;

      // Cache miss → busca na rede e armazena para uso futuro (offline)
      return fetch(event.request).then(response => {
        // Cacheia apenas respostas bem-sucedidas (não cacheia erros)
        if (response && response.ok) {
          const clone = response.clone();
          caches.open(CACHE_NAME).then(cache => cache.put(event.request, clone));
        }
        return response;
      }).catch(() => {
        // Rede indisponível e recurso não está em cache.
        // Para navegação (HTML), retorna o index.html cacheado.
        if (event.request.destination === 'document') {
          return caches.match('./index.html');
        }
        // Para demais recursos, retorna 503 informativo.
        return new Response('Recurso indisponível offline.', {
          status: 503,
          headers: { 'Content-Type': 'text/plain; charset=utf-8' },
        });
      });
    })
  );
});
