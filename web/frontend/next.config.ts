import type { NextConfig } from "next";

/**
 * Tarayıcı yalnızca bu sitenin /api/* yoluna istek atar; istek yerel FastAPI backend'e iletilir.
 * Harici API veya bulut servisi yoktur (kalıcı proje kuralı). Adres yalnızca yerel olabilir.
 */
const BACKEND_URL = process.env.EKG_BACKEND_URL ?? "http://127.0.0.1:8000";
if (!/^http:\/\/(127\.0\.0\.1|localhost)(:\d+)?$/.test(BACKEND_URL)) {
  throw new Error("EKG_BACKEND_URL yalnızca yerel bir adres olabilir (127.0.0.1 veya localhost).");
}

const nextConfig: NextConfig = {
  async rewrites() {
    return [{ source: "/api/:path*", destination: `${BACKEND_URL}/:path*` }];
  },
  cacheComponents: true,
  partialPrefetching: true,
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
};

export default nextConfig;
