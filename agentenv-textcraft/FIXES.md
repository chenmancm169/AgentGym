# TextCraft 环境问题修复指南

## 问题总结

通过分析控制台日志，发现了以下 4 个主要问题：

### 1. 🔴 **关键错误：AI API 404 错误**

```
POST http://localhost:5173/v1/chat/completions net::ERR_ABORTED 404 (Not Found)
```

**原因**：前端尝试调用 AI API 但找不到端点

**解决方案**：

- ✅ 已在 `vite.config.js` 中添加 AI API 代理配置
- 🔧 **需要你手动操作**：修改 `vite.config.js` 中的 AI 服务器地址

打开 `/hpc2hdd/home/mchen650/AgentGym/env-visualization/vite.config.js`，找到：

```javascript
'/v1': {
  target: 'http://localhost:8000',  // 修改为你的AI服务器地址
  changeOrigin: true,
  secure: false
}
```

将 `http://localhost:8000` 改为你实际的 AI 服务器地址，例如：

- 如果使用 OpenAI API: `https://api.openai.com`
- 如果使用本地 AI 服务器: `http://localhost:你的端口`

**修改后需要重启 Vite 开发服务器**：

```bash
# 停止当前服务器 (Ctrl+C)
# 然后重新启动
cd /hpc2hdd/home/mchen650/AgentGym/env-visualization
npm run dev
```

---

### 2. 🟡 **环境重置错误**

```
❌ Failed to reset environment: TypeError: Cannot read properties of undefined (reading 'raw')
```

**原因**：代码没有检查 `observation` 对象是否存在就访问其 `raw` 属性

**解决方案**：

- ✅ 已修复 `EnvironmentView.vue` 中的空值检查
- 现在会先检查 `observation` 是否为对象类型再访问 `raw` 属性

---

### 3. 🟡 **Vue 警告：未声明的事件**

```
[Vue warn]: Component emitted event "state-processed" but it is neither declared in the emits option
```

**原因**：`TextcraftViewer.vue` 发出事件但未在组件中声明

**解决方案**：

- ✅ 已在 `TextcraftViewer.vue` 的 `emits` 数组中添加 `'state-processed'`
- 这个警告不再出现

---

### 4. 🟢 **观察内容过长截断**

```
⚠️ ActionInput: observation too long, truncating
```

**原因**：观察文本超过 600 字符被截断

**解决方案**：

- ✅ 已将截断阈值从 600 提升到 2000 字符
- ✅ 改进了截断提示信息，更加友好
- 截断后会显示："... [Content truncated for display. Full observation is available in the environment state]"

---

## 使用步骤

### 1. 配置 AI 服务器（必须）

编辑 `vite.config.js` 中的 AI 服务器地址：

```javascript
'/v1': {
  target: 'http://YOUR_AI_SERVER_ADDRESS',  // ← 修改这里
  changeOrigin: true,
  secure: false
}
```

### 2. 重启开发服务器

```bash
cd /hpc2hdd/home/mchen650/AgentGym/env-visualization
npm run dev
```

### 3. 重启 TextCraft 后端服务器（如果还在运行）

```bash
# 找到 TextCraft 服务器进程并重启
# 或者如果有启动脚本，重新运行它
```

### 4. 清除浏览器缓存并刷新

- 在浏览器中打开开发者工具 (F12)
- 右键点击刷新按钮
- 选择 "清空缓存并硬性重新加载"

---

## 验证修复

修复完成后，你应该看到：

1. ✅ **没有 404 错误**：AI API 调用成功
2. ✅ **没有环境重置错误**：点击重置按钮正常工作
3. ✅ **没有 Vue 警告**：`state-processed` 事件警告消失
4. ✅ **更长的观察内容**：截断阈值提升到 2000 字符

---

## 如果问题仍然存在

### AI API 404 问题

1. 检查 AI 服务器是否正在运行
2. 验证服务器地址和端口是否正确
3. 查看 AI 服务器日志确认是否接收到请求

### 需要查看 AI 服务器配置

检查 `aiAgent.js` 中的配置：

```bash
# 查看当前 AI 配置
grep -A 10 "baseUrl" /hpc2hdd/home/mchen650/AgentGym/env-visualization/src/shared/services/aiAgent.js
```

---

## 技术细节

### 修改的文件

1. ✅ `vite.config.js` - 添加 AI API 代理
2. ✅ `src/views/EnvironmentView.vue` - 修复空值检查
3. ✅ `src/environments/textcraft/components/TextcraftViewer.vue` - 添加事件声明
4. ✅ `src/shared/components/ActionInput.vue` - 提升截断阈值

### 代码变更摘要

- 添加 `/v1` 代理路由到 `vite.config.js`
- 在访问 `observation.raw` 前添加类型检查
- 在 `emits` 数组中添加 `'state-processed'`
- 将 `MAX_CONTENT_LENGTH` 从 600 提升到 2000

---

## 下一步

修复完成后，你可以：

1. 测试环境创建和重置功能
2. 测试 AI 自动操作功能
3. 查看控制台确认没有错误
4. 开始正常使用 TextCraft 环境

如有其他问题，请查看浏览器控制台的新日志信息。
