import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [react()],
  // Only VITE_-prefixed variables reach the bundle (Req 18.1, 18.10).
  envPrefix: "VITE_",
  server: {
    port: 3000,
    strictPort: true,
  },
});
