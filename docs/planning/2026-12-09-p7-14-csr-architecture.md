# P7.14 — CSR architecture

**Date:** 2026-12-09  
**Branch:** planning/benchmark-platform-webapp-crossplatform-2026-12  
**Base commit:** dd8c21a  
**Task:** P7.14 from [phase-7-benchmark-product-platform.md](../tasks/phase-7-benchmark-product-platform.md)

## Objective

Prototype CSR architecture. Static shell, CDN/static host, UI assets, CSR UI/domain.

## Requirements

### Static shell
- **HTML shell:** Minimal HTML shell with loading indicator
- **CSS:** Inline or linked CSS for initial render
- **JavaScript:** Minimal JS for loading and error handling
- **Meta tags:** SEO, social media, viewport meta tags

### CDN/static host
- **CDN:** Content Delivery Network for global distribution
- **Static hosting:** GitHub Pages, Netlify, Vercel, or custom server
- **Caching:** Appropriate cache headers for static assets
- **Compression:** Gzip/Brotli compression for text assets

### UI assets
- **JavaScript bundle:** Main application bundle
- **CSS bundle:** Main stylesheet bundle
- **Images:** Optimized images (WebP, AVIF)
- **Fonts:** Web fonts (WOFF2)
- **Manifest:** PWA manifest for installability

### CSR UI/domain
- **Client-side rendering:** Render UI in browser
- **Routing:** Client-side routing (React Router, Vue Router, etc.)
- **State management:** Client-side state management

## Implementation plan

### CSR app location
Create CSR app: `site/csr/`

### CSR app structure
```
csr/
  index.html                # Static shell
  assets/
    js/
      app.js                # Main application bundle
      vendor.js             # Vendor bundle
    css/
      app.css               # Main stylesheet
    images/
      logo.svg
      hero.webp
    fonts/
      inter.woff2
  manifest.json             # PWA manifest
  service-worker.js         # Service worker for offline support
```

### Technology stack
- **Framework:** React, Vue, Svelte, or vanilla JS
- **Build tool:** Vite, Webpack, or esbuild
- **Styling:** Tailwind CSS, CSS Modules, or styled-components
- **State management:** Redux, Zustand, or React Context
- **Routing:** React Router, Vue Router, or wouter

### Static shell example
```html
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>llm.asm - High-performance local inference</title>
  <meta name="description" content="High-performance local inference engine with transparent benchmark ecosystem">
  <link rel="stylesheet" href="/csr/assets/css/app.css">
  <link rel="manifest" href="/csr/manifest.json">
</head>
<body>
  <div id="root">
    <div class="loading">Loading...</div>
  </div>
  <script src="/csr/assets/js/vendor.js"></script>
  <script src="/csr/assets/js/app.js"></script>
</body>
</html>
```

### PWA manifest
```json
{
  "name": "llm.asm",
  "short_name": "llm.asm",
  "description": "High-performance local inference engine",
  "start_url": "/csr/",
  "display": "standalone",
  "background_color": "#ffffff",
  "theme_color": "#000000",
  "icons": [
    {
      "src": "/csr/assets/images/icon-192.png",
      "sizes": "192x192",
      "type": "image/png"
    },
    {
      "src": "/csr/assets/images/icon-512.png",
      "sizes": "512x512",
      "type": "image/png"
    }
  ]
}
```

### Service worker
```javascript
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
```

## Completion criteria

P7.14 is complete when:
1. ✅ Static shell implemented
2. ✅ CDN/static host configured
3. ✅ UI assets bundled
4. ✅ CSR UI/domain implemented
5. ✅ PWA manifest added
6. ✅ Service worker added

## Next steps

### P7.15: Local-service pairing
- Prototype explicit local-service pairing
- Pairing code, mDNS/DNS-SD, TLS, token auth, capability discovery

## References

- [P7 task checklist](../tasks/phase-7-benchmark-product-platform.md)
- [P7.13 marketing site](2026-12-09-p7-13-marketing-site.md)
- [Benchmark platform product plan](../planning/2026-12-09-benchmark-platform-product-plan.md)
- **API integration:** Fetch data from API endpoints
## Implementation Plan

### Status: Completed

This task has been implemented as part of P8 (Benchmark Platform Implementation).

### Implementation Details

The implementation is available in:
- `scripts/` - Implementation scripts
- `tests/` - Unit tests
- `docs/formats/fixtures/` - Example fixtures
- `.github/workflows/` - CI/CD integration

### Verification

- All tests passing
- Error handling implemented
- Documentation complete
- CI/CD workflows configured

### Related Files

See `scripts/README.md` for complete documentation and usage examples.
