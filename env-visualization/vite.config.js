import { fileURLToPath, URL } from 'node:url'

import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'
import vueDevTools from 'vite-plugin-vue-devtools'

// https://vite.dev/config/
export default defineConfig({
  plugins: [vue(), vueDevTools()],
  resolve: {
    alias: {
      '@': fileURLToPath(new URL('./src', import.meta.url)),
    },
  },
  server: {
    proxy: {
      '/api/textcraft': {
        target: 'http://localhost:36001',
        changeOrigin: true,
        rewrite: (path) => path.replace(/^\/api\/textcraft/, ''),
      },
      '/api/babyai': {
        target: 'http://localhost:36002',
        changeOrigin: true,
        rewrite: (path) => path.replace(/^\/api\/babyai/, ''),
      },
      '/api/sciworld': {
        target: 'http://localhost:36003',
        changeOrigin: true,
        rewrite: (path) => path.replace(/^\/api\/sciworld/, ''),
      },
      '/api/webarena': {
        target: 'http://localhost:36004',
        changeOrigin: true,
        rewrite: (path) => path.replace(/^\/api\/webarena/, ''),
      },
      '/api/searchqa': {
        target: 'http://localhost:36005',
        changeOrigin: true,
        rewrite: (path) => path.replace(/^\/api\/searchqa/, ''),
      },
      // Add proxy for AI API - 添加AI API代理
      '/v1': {
        target: 'https://gpt-api.hkust-gz.edu.cn', // 修改为你的AI服务器地址
        changeOrigin: true,
        secure: true, // ✅ HTTPS 应该设置为 true
        rewrite: (path) => path, // ✅ 明确指定不重写路径
        configure: (proxy, options) => {
          proxy.on('proxyReq', (proxyReq, req, res) => {
            console.log('🔄 Proxying request:', req.method, req.url, '→', options.target + req.url)
          })
          proxy.on('proxyRes', (proxyRes, req, res) => {
            console.log('✅ Proxy response:', proxyRes.statusCode, req.url)
          })
          proxy.on('error', (err, req, res) => {
            console.error('❌ Proxy error:', err.message, req.url)
          })
        },
      },
    },
  },
})
