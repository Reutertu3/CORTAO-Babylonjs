import { defineConfig } from "vite";

// The lookup table lies outside this folder, in /tables.
export default defineConfig({ server: { fs: { allow: ["../.."] } } });
