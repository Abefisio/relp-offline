// RELP Thermal Analysis — Service Worker v5
// Estratégia: precache local no install (crítico) + warm-up best-effort do CDN (stlite.js)
// + cache-first dinâmico para Pyodide/wheels durante o primeiro carregamento online.
// Após o primeiro carregamento completo, tudo fica em cache → offline total.
// Range requests (.wasm no iOS Safari) são sintetizados a partir do cache.

const CACHE_NAME = 'relp-v5';

// ── Arquivos locais: pré-cacheados no install (devem existir no servidor) ─────
const LOCAL_PRECACHE = [
  './',
  './index.html',
  './manifest.json',
  './app_offline.py',

  './app/static/brain-bg.jpg',

  './icons/icon-180.png',
  './icons/icon-192.png',
  './icons/icon-512.png',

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

// ── CDN warm-up: stlite.js + Pyodide 0.25.2 + stdlib ─────────────────────────
// Cacheados no install (best-effort); falha individual não quebra o install.
// Pyodide e wheels extras ficam no cache dinâmico (fetch handler) durante 1ª carga.
const CDN_WARMUP = [
  'https://cdn.jsdelivr.net/npm/@stlite/mountable@0.75.0/build/stlite.js',
  'https://cdn.jsdelivr.net/pyodide/v0.25.2/full/pyodide.js',
  'https://cdn.jsdelivr.net/pyodide/v0.25.2/full/pyodide.asm.js',
  'https://cdn.jsdelivr.net/pyodide/v0.25.2/full/pyodide.asm.wasm',
  'https://cdn.jsdelivr.net/pyodide/v0.25.2/full/python_stdlib.zip',
  'https://cdn.jsdelivr.net/pyodide/v0.25.2/full/pyodide-lock.json',
];

// ── Install: precache local (crítico) + warm-up CDN (best-effort) ─────────────
self.addEventListener('install', event => {
  event.waitUntil(
    caches.open(CACHE_NAME).then(async cache => {
      // Precache local: cada arquivo individualmente para evitar falha em cascata
      await Promise.allSettled(
        LOCAL_PRECACHE.map(url => cache.add(url).catch(err => {
          console.warn('[SW] precache local falhou:', url, err);
        }))
      );

      // Warm-up CDN: best-effort — falha silenciosa; serão cacheados dinamicamente
      await Promise.allSettled(
        CDN_WARMUP.map(url =>
          fetch(url, { mode: 'cors', credentials: 'omit' })
            .then(r => { if (r.ok) return cache.put(url, r); })
            .catch(() => {})
        )
      );

      return self.skipWaiting();
    })
  );
});

// ── Activate: limpa caches antigos e assume controle das abas ─────────────────
self.addEventListener('activate', event => {
  event.waitUntil(
    caches.keys()
      .then(keys => Promise.all(
        keys.filter(k => k !== CACHE_NAME).map(k => caches.delete(k))
      ))
      .then(() => self.clients.claim())
      .then(() => self.clients.matchAll({ type: 'window' }))
      .then(clients => {
        clients.forEach(c => c.postMessage({ type: 'SW_ACTIVE', cache: CACHE_NAME }));
      })
  );
});

// ── Fetch: cache-first + range requests + caching dinâmico de CDN ─────────────
self.addEventListener('fetch', event => {
  if (event.request.method !== 'GET') return;
  const url = event.request.url;
  if (!url.startsWith('http')) return;

  // Range requests (Safari iOS usa para .wasm e arquivos grandes)
  if (event.request.headers.get('range')) {
    event.respondWith(handleRangeRequest(event.request));
    return;
  }

  event.respondWith(
    caches.match(event.request).then(cached => {
      if (cached) return cached;

      return fetch(event.request).then(response => {
        if (response && response.ok && response.status < 400) {
          const clone = response.clone();
          caches.open(CACHE_NAME).then(cache => cache.put(event.request, clone));
        }
        return response;
      }).catch(() => {
        if (event.request.destination === 'document') {
          return caches.match('./index.html');
        }
        return new Response('Recurso indisponível offline.', {
          status: 503,
          headers: { 'Content-Type': 'text/plain; charset=utf-8' },
        });
      });
    })
  );
});

// ── Range request handler: sintetiza resposta 206 a partir do cache completo ──
async function handleRangeRequest(request) {
  const cache = await caches.open(CACHE_NAME);
  const cached = await cache.match(new Request(request.url));
  if (cached) {
    const buffer = await cached.arrayBuffer();
    const rangeHeader = request.headers.get('range') || '';
    const match = /bytes=(\d*)-(\d*)/.exec(rangeHeader);
    const start = match && match[1] !== '' ? parseInt(match[1]) : 0;
    const end = match && match[2] !== '' ? parseInt(match[2]) : buffer.byteLength - 1;
    const sliced = buffer.slice(start, end + 1);
    return new Response(sliced, {
      status: 206,
      headers: {
        'Content-Range': `bytes ${start}-${end}/${buffer.byteLength}`,
        'Content-Length': String(sliced.byteLength),
        'Content-Type': cached.headers.get('Content-Type') || 'application/octet-stream',
        'Accept-Ranges': 'bytes',
      },
    });
  }
  // Não está em cache: vai para a rede (e cacheia o resultado completo)
  return fetch(request).then(response => {
    if (response && response.ok) {
      caches.open(CACHE_NAME).then(cache => cache.put(new Request(request.url), response.clone()));
    }
    return response;
  }).catch(() => new Response('Recurso indisponível offline.', { status: 503 }));
}
