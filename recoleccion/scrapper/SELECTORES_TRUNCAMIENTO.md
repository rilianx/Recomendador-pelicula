# Truncamiento de reseñas en Letterboxd: selectores verificados

Verificado el 2026-12-03 sobre el HTML estático (sin ejecutar JavaScript) de:
`/joelhaver/reviews/page/1/`, `/philbertdy/reviews/page/1/`, `/joelhaver/film/perfect-days-2023/`,
`/joelhaver/film/paris-texas/`, `/philbertdy/film/parasite-2019/` y dos respuestas de `/s/full-text/viewing:ID/`.

## Página de listado `/{usuario}/reviews/page/N/`

- Cada reseña es un `article.production-viewing`.
- El texto va en `div.js-review-body` (también tiene `js-collapsible-text`, `body-text`, `-prose`).
- `data-full-text-url="/s/full-text/viewing:ID/"` está en **todas** las reseñas, truncadas o no:
  no sirve como indicador.
- **Indicador de truncamiento:** el `p` va dentro de `div.collapsed-text`:

  ```html
  <div class="body-text -prose -reset js-review-body js-collapsible-text"
       data-full-text-url="/s/full-text/viewing:1599384661/" lang="en">
    <div class="collapsed-text"><p>I saw this originally … trying to understand the actions…</p></div>
  </div>
  ```

- El extracto termina en "…". En las 2 páginas vistas, las 16 reseñas truncadas tenían 77–80 palabras.
- El HTML estático no tiene ningún enlace "more" (lo agrega el JavaScript).
- El permalink de la reseña es el `a[href^="/{usuario}/film/"]` del artículo y puede llevar un
  número: `/{usuario}/film/{slug}/1/`. `[data-target-link]` apunta a la película (`/film/{slug}/`),
  no a la reseña.

## Texto completo

- `/s/full-text/viewing:ID/` devuelve solo los `<p>` del texto completo (167 y 175 palabras en
  los dos casos vistos). Es idéntico al de la página individual.
- Página individual `/{usuario}/film/{slug}[/N]/`: `div.js-review-body` sin `collapsed-text` y
  con el texto completo.
- **Ojo:** si el usuario reseñó la misma película varias veces, `/{usuario}/film/{slug}/`
  muestra solo una de ellas (en `paris-texas`, una de 10 palabras en vez de la truncada de
  175). Hay que usar el permalink con número o el `viewing:ID`.

## Spoilers

- En la página individual, `div.js-spoiler-container` es un aviso
  (`data-js-hide-on-trigger="spoiler.reveal"`) que tapa el texto. **El texto completo sí está en
  el HTML** (346 palabras en `philbertdy/parasite-2019`).
- En las páginas de listado vistas no había reseñas con spoilers: su marcado ahí **no está
  verificado**.

## Acceso

Cloudflare responde 403 ("Just a moment...") a algunas peticiones; en 3 de las 8 URLs, el primer intento
falló y el segundo, con otro perfil de `curl_cffi`, pasó.
