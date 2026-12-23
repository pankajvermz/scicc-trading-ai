self.addEventListener('install',e=>e.waitUntil(caches.open('s1').then(c=>c.addAll(['./','index.html','manifest.webmanifest','icon.svg']))));
self.addEventListener('fetch',e=>{if(e.request.method!=='GET'||e.request.url.includes('/chat')||e.request.url.includes('/analyze'))return;e.respondWith(fetch(e.request).catch(()=>caches.match(e.request)))});
