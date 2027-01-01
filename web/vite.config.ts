import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// base: './' ensures GitHub Pages subpath hosting works seamlessly
export default defineConfig({
  base: './',
  plugins: [react()],
  optimizeDeps: {
    exclude: ['onnxruntime-web'],
  },
})
