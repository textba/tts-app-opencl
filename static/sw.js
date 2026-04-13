const CACHE_NAME = "opencl-tts-v1";
const PRECACHE = [
  "/",
  "/static/style.css",
  "/static/app.js",
  "/static/manifest.json",
  "https://cdnjs.cloudflare.com/ajax/libs/cropperjs/1.6.2/cropper.min.css",
  "https://cdnjs.cloudflare.com/ajax/libs/cropperjs/1.6.2/cropper.min.js",
];

self.addEventListener("install", (e) => {
  e.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(PRECACHE))
  );
  self.skipWaiting();
});

self.addEventListener("activate", (e) => {
  e.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k)))
    )
  );
  self.clients.claim();
});

self.addEventListener("fetch", (e) => {
  const url = new URL(e.request.url);

  if (
    e.request.method !== "GET" ||
    url.pathname.startsWith("/synthesize") ||
    url.pathname.startsWith("/ocr") ||
    url.pathname.startsWith("/ask-ai") ||
    url.pathname.startsWith("/kernels") ||
    url.pathname.startsWith("/explain-kernel") ||
    url.pathname.startsWith("/validate-kernel") ||
    url.pathname.includes("/audio/")
  ) {
    return;
  }

  e.respondWith(
    caches.match(e.request).then((cached) => {
      const fetched = fetch(e.request).then((res) => {
        if (res.ok) {
          const clone = res.clone();
          caches.open(CACHE_NAME).then((cache) => cache.put(e.request, clone));
        }
        return res;
      });
      return cached || fetched;
    })
  );
});
