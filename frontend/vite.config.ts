import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const proxyTarget = process.env.VITE_API_PROXY_TARGET || "http://localhost:8000";

const apiProxy = {
  "/api": {
    target: proxyTarget,
    changeOrigin: true,
  },
  "/health": {
    target: proxyTarget,
    changeOrigin: true,
  },
  "/ready": {
    target: proxyTarget,
    changeOrigin: true,
  },
  "/metrics": {
    target: proxyTarget,
    changeOrigin: true,
  },
};

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: apiProxy,
  },
  preview: {
    port: 4173,
    proxy: apiProxy,
  },
});
