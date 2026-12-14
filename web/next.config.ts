import type { NextConfig } from "next";

// Static export: `npm run build` writes a plain HTML/CSS/JS site to `out/`,
// which Netlify or Render serve as-is (no Node server needed).
// cacheComponents / partialPrefetching are not supported with static export
// (node_modules/next/dist/docs/app/guides/static-exports.md), so they stay off.
const nextConfig: NextConfig = {
  output: "export",
  images: { unoptimized: true },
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
