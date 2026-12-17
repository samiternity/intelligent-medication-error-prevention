const SUPABASE_MCP_BASE = "https://edqnbuucdswebmhvpnbz.supabase.co/functions/v1/safemix-mcp";

const CORS_HEADERS: Record<string, string> = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, POST, HEAD, OPTIONS",
  "Access-Control-Allow-Headers": "Authorization, Content-Type, Accept, Mcp-Session-Id",
};

function json(data: unknown, status = 200, extra: Record<string, string> = {}): Response {
  return new Response(JSON.stringify(data), {
    status,
    headers: { "Content-Type": "application/json", ...CORS_HEADERS, ...extra },
  });
}

export default {
  async fetch(request: Request): Promise<Response> {
    if (request.method === "OPTIONS") {
      return new Response(null, { status: 204, headers: CORS_HEADERS });
    }

    const url = new URL(request.url);
    const origin = url.origin;
    const path = url.pathname;

    // 1. RFC 9728 Protected Resource Metadata (root + /mcp suffix)
    if (
      request.method === "GET" &&
      (path === "/.well-known/oauth-protected-resource" ||
        path === "/.well-known/oauth-protected-resource/mcp")
    ) {
      return json({
        resource: `${origin}/mcp`,
        resource_name: "safemix",
        authorization_servers: [origin],
        bearer_methods_supported: ["header"],
        scopes_supported: ["safemix:read", "safemix:write"],
      });
    }

    // 2. RFC 8414 & OIDC Authorization Server Metadata (at exact origin root)
    if (
      request.method === "GET" &&
      (path === "/.well-known/oauth-authorization-server" ||
        path === "/.well-known/oauth-authorization-server/mcp" ||
        path === "/.well-known/openid-configuration")
    ) {
      return json({
        issuer: origin,
        authorization_endpoint: `${origin}/oauth/authorize`,
        token_endpoint: `${origin}/oauth/token`,
        registration_endpoint: `${origin}/oauth/register`,
        response_types_supported: ["code"],
        grant_types_supported: ["authorization_code"],
        code_challenge_methods_supported: ["S256"],
        token_endpoint_auth_methods_supported: ["none"],
        scopes_supported: ["safemix:read", "safemix:write"],
        service_documentation: "https://safemix.streamlit.app",
        logo_uri: `${origin}/icon.svg`,
      });
    }

    // 3. HEAD probe on / or /mcp
    if (request.method === "HEAD") {
      return new Response(null, {
        status: 200,
        headers: { "Content-Type": "application/json", ...CORS_HEADERS },
      });
    }

    // 4. Proxy /icon.svg, /oauth/*, and /mcp (or /) to Supabase Edge Function
    const upstreamSubPath = path === "/mcp" ? "" : path === "/" ? "" : path;
    const upstreamUrl = `${SUPABASE_MCP_BASE}${upstreamSubPath}${url.search}`;

    const headers = new Headers(request.headers);
    headers.set("x-safemix-origin", origin);
    headers.delete("host");

    const init: RequestInit = {
      method: request.method,
      headers,
      redirect: "manual",
    };
    if (request.method !== "GET" && request.method !== "HEAD") {
      init.body = await request.arrayBuffer();
    }

    const upstreamResp = await fetch(upstreamUrl, init);
    const outHeaders = new Headers(upstreamResp.headers);
    for (const [k, v] of Object.entries(CORS_HEADERS)) {
      outHeaders.set(k, v);
    }
    if (path === "/oauth/authorize" && upstreamResp.status === 200) {
      outHeaders.set("Content-Type", "text/html; charset=utf-8");
      outHeaders.delete("Content-Security-Policy");
      outHeaders.delete("X-Content-Type-Options");
    }
    if (path === "/icon.svg" && upstreamResp.status === 200) {
      outHeaders.set("Content-Type", "image/svg+xml");
      outHeaders.delete("Content-Security-Policy");
    }
    if (upstreamResp.status === 401) {
      outHeaders.set(
        "WWW-Authenticate",
        `Bearer resource_metadata="${origin}/.well-known/oauth-protected-resource"`
      );
    }

    return new Response(upstreamResp.body, {
      status: upstreamResp.status,
      headers: outHeaders,
    });
  },
};
