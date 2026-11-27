import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // Minimal server bundle for the production image. `next dev` ignores this.
  output: "standalone",
  async rewrites() {
    // Read when the config loads: `next dev`, and `next build` for production.
    // Local npm scripts leave API_URL unset and keep the FastAPI dev port.
    return [
      {
        source: "/api/:path*",
        destination: `${process.env.API_URL || "http://127.0.0.1:8000"}/api/:path*`,
      },
    ];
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
