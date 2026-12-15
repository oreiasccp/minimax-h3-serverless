/**
 * Zero-egress Cloudflare R2 media relay for minimax-h3-serverless.
 * Supports streaming PUT / GET / HEAD / DELETE under /files/<key> with Bearer auth.
 */

const ALLOWED_PREFIXES = ["tmp/", "loras/", "refs/", "outputs/"];

function timingSafeEqual(a, b) {
  const enc = new TextEncoder();
  const ba = enc.encode(a);
  const bb = enc.encode(b);
  if (ba.byteLength !== bb.byteLength) return false;
  let diff = 0;
  for (let i = 0; i < ba.byteLength; i++) diff |= ba[i] ^ bb[i];
  return diff === 0;
}

function sanitizeKey(pathname) {
  if (!pathname.startsWith("/files/")) return null;
  const raw = decodeURIComponent(pathname.slice("/files/".length)).replace(/^\/+/, "");
  if (!raw || raw.includes("..") || raw.includes("\\")) return null;
  if (!ALLOWED_PREFIXES.some((p) => raw.startsWith(p))) return null;
  return raw;
}

function authorized(request, env) {
  const token = env.MEDIA_RELAY_TOKEN;
  if (!token) return false;
  const auth = request.headers.get("Authorization") || "";
  if (!auth.startsWith("Bearer ")) return false;
  return timingSafeEqual(auth.slice(7).trim(), token);
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.pathname === "/health" && request.method === "GET") {
      return Response.json({ ok: true, service: "minimax-h3-media-relay" });
    }
    if (!authorized(request, env)) {
      return Response.json({ error: "unauthorized" }, { status: 401 });
    }

    const key = sanitizeKey(url.pathname);
    if (!key) {
      return Response.json({ error: "invalid_key", allowed_prefixes: ALLOWED_PREFIXES }, { status: 400 });
    }

    if (request.method === "PUT") {
      const contentType = request.headers.get("Content-Type") || "application/octet-stream";
      const obj = await env.MEDIA_BUCKET.put(key, request.body, {
        httpMetadata: { contentType },
      });
      return Response.json({
        ok: true,
        key,
        size: obj?.size ?? null,
        etag: obj?.httpEtag ?? null,
        url: `${url.origin}/files/${key}`,
      });
    }

    if (request.method === "GET" || request.method === "HEAD") {
      const obj = request.method === "HEAD"
        ? await env.MEDIA_BUCKET.head(key)
        : await env.MEDIA_BUCKET.get(key);
      if (!obj) return Response.json({ error: "not_found" }, { status: 404 });
      const headers = new Headers();
      obj.writeHttpMetadata(headers);
      headers.set("etag", obj.httpEtag);
      headers.set("content-length", String(obj.size));
      return new Response(request.method === "HEAD" ? null : obj.body, { headers });
    }

    if (request.method === "DELETE") {
      await env.MEDIA_BUCKET.delete(key);
      return Response.json({ ok: true, deleted: key });
    }

    return Response.json({ error: "method_not_allowed" }, { status: 405 });
  },
};
