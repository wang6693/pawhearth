import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

// base './' => relative asset URLs, deploys to GitHub Pages project paths or Cloudflare Pages unchanged.
export default defineConfig({
  base: './',
  plugins: [react(), tailwindcss()],
})
