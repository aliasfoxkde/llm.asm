// Service worker for offline support
self.addEventListener('install', (event) => {
  event.waitUntil(
    caches.open('llm-asm-v1').then((cache) => {
      return cache.addAll([
        '/csr/',
        '/csr/assets/css/app.css',
        '/csr/assets/js/app.js',
        '/csr/assets/js/vendor.js'
      ]);
    })
  );
});

self.addEventListener('fetch', (event) => {
  event.respondWith(
    caches.match(event.request).then((response) => {
      return response || fetch(event.request);
    })
  );
});
