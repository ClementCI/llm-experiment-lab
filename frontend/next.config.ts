import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  reactStrictMode: true,
  // Emits a self-contained server bundle so the runtime image does not need
  // node_modules. Required by the Dockerfile's final stage.
  output: "standalone",
};

export default nextConfig;
