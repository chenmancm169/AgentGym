# TextCraft Console Error Analysis and Fixes

## 问题分析结果

根据控制台日志 `/hpc2hdd/home/mchen650/AgentGym/agentenv-textcraft/debug/console.log` (6778 行) 的分析，发现了 **4 个主要问题**：

---

## 问题 1: 🔴 AI API 404 错误 (最严重)

### 错误信息

```
POST http://localhost:5173/v1/chat/completions net::ERR_ABORTED 404 (Not Found)
❌ Error in generateFromConversation: Error: AI API request failed: 404 Not Found
```

### 根本原因

- 前端的 `aiAgent.js` 服务默认 `baseUrl = ''`（空字符串）
- 这导致所有 AI API 请求都发送到相对路径，即前端 Vite 开发服务器 `http://localhost:5173`
- Vite 服务器没有 `/v1/chat/completions` 端点，因此返回 404

### 影响

- ❌ AI 自动操作功能完全失效
- ✅ 系统自动降级为 fallback 模式（使用预设的 `inventory` 命令）
- 用户无法使用 AI 智能生成动作

### 解决方案

**✅ 已修复：** 在 `vite.config.js` 中添加了 AI API 代理配置：

```javascript
'/v1': {
  target: 'http://localhost:8000',  // AI 服务器地址
  changeOrigin: true,
  secure: false
}
```

**⚠️ 需要手动操作：**

1. 打开 `env-visualization/vite.config.js`
2. 修改 `target: 'http://localhost:8000'` 为你实际的 AI 服务器地址
3. 重启 Vite 开发服务器：
   ```bash
   cd env-visualization
   npm run dev
   ```

### 如何确认修复成功

- 控制台不再出现 404 错误
- 可以看到 `✅ AI API response received` 日志
- 自动操作会生成智能的动作而不是总是 `inventory`

---

## 问题 2: 🟡 环境重置错误

### 错误信息

```
❌ Failed to reset environment: TypeError: Cannot read properties of undefined (reading 'raw')
    at onEnvironmentReset (EnvironmentView.vue:127:47)
```

### 根本原因

代码在访问 `data.result.data.observation.raw` 前没有检查 `observation` 是否存在：

```javascript
// 错误的代码
else if (data.result.data.observation.raw) {  // 如果 observation 是 undefined 就会报错
  resetMessage = data.result.data.observation.raw
}
```

### 影响

- ❌ 点击 "Reset" 按钮时环境重置失败
- ❌ 组件状态可能不一致
- ✅ 不影响正常的环境初始化

### 解决方案

**✅ 已修复：** 添加了类型检查：

```javascript
// 修复后的代码
else if (data.result.data.observation &&
         typeof data.result.data.observation === 'object' &&
         data.result.data.observation.raw) {
  resetMessage = data.result.data.observation.raw
}
```

**文件：** `src/views/EnvironmentView.vue:127`

### 如何确认修复成功

- 点击 Reset 按钮正常工作
- 控制台不再出现 "Cannot read properties of undefined" 错误

---

## 问题 3: 🟡 Vue 组件事件未声明警告

### 警告信息

```
[Vue warn]: Component emitted event "state-processed" but it is neither declared
in the emits option nor as an "onStateProcessed" prop.
  at <TextcraftViewer ...>
```

这个警告出现了 **30+ 次**（贯穿整个日志）

### 根本原因

`TextcraftViewer.vue` 组件在 `processStateData()` 方法中发出 `state-processed` 事件：

```javascript
// 发出事件但没有在 emits 中声明
this.$emit("state-processed", {
  goal: this.goal,
  observation,
});
```

但在组件定义中的 `emits` 数组里缺少这个事件：

```javascript
emits: [
  'action-executed',
  'goal-completed',
  'state-updated',
  'environment-reset'  // 缺少 'state-processed'
],
```

### 影响

- ⚠️ Vue 开发模式警告（不影响功能）
- 不符合 Vue 3 最佳实践
- 代码质量问题

### 解决方案

**✅ 已修复：** 在 `emits` 数组中添加了 `'state-processed'`：

```javascript
emits: [
  'action-executed',
  'goal-completed',
  'state-updated',
  'environment-reset',
  'state-processed'  // 新增
],
```

**文件：** `src/environments/textcraft/components/TextcraftViewer.vue:71`

### 如何确认修复成功

- 控制台不再出现 `[Vue warn]: Component emitted event "state-processed"` 警告

---

## 问题 4: 🟢 观察内容过长截断

### 警告信息

```
⚠️ ActionInput: observation too long, truncating
```

### 根本原因

`ActionInput.vue` 中硬编码了 600 字符的截断限制：

```javascript
if (processedContent.length > 600 && type === "response") {
  console.warn("⚠️ ActionInput: observation too long, truncating");
  processedContent = processedContent.substring(0, 600) + "...";
}
```

对于 TextCraft 的观察文本（通常包含大量的 crafting 命令列表），600 字符太少了。

### 影响

- ⚠️ 用户无法在历史记录中看到完整的观察内容
- 可能导致信息丢失
- 不影响核心功能（完整数据仍在环境状态中）

### 解决方案

**✅ 已改进：**

1. 将截断阈值从 600 提升到 **2000 字符**
2. 改进了截断提示信息：

```javascript
const MAX_CONTENT_LENGTH = 2000; // 提升到 2000
if (processedContent.length > MAX_CONTENT_LENGTH && type === "response") {
  console.log(
    `ℹ️ ActionInput: observation is ${processedContent.length} chars, truncating to ${MAX_CONTENT_LENGTH}`
  );
  processedContent =
    processedContent.substring(0, MAX_CONTENT_LENGTH) +
    "\n\n... [Content truncated for display. Full observation is available in the environment state]";
}
```

**文件：** `src/shared/components/ActionInput.vue:192`

### 如何确认修复成功

- 大多数观察内容不再被截断
- 如果截断，会看到更友好的提示信息
- 日志级别从 `warn` 降为 `log`

---

## 修复文件总览

| 文件                                                                          | 修改内容                          | 优先级 |
| ----------------------------------------------------------------------------- | --------------------------------- | ------ |
| `env-visualization/vite.config.js`                                            | 添加 AI API 代理 `/v1`            | 🔴 高  |
| `env-visualization/src/views/EnvironmentView.vue`                             | 修复空值检查 (line 127)           | 🟡 中  |
| `env-visualization/src/environments/textcraft/components/TextcraftViewer.vue` | 添加 `'state-processed'` 到 emits | 🟡 中  |
| `env-visualization/src/shared/components/ActionInput.vue`                     | 提升截断阈值到 2000               | 🟢 低  |

---

## 使用指南

### 步骤 1: 配置 AI 服务器地址 (必须)

编辑 `env-visualization/vite.config.js`，找到新添加的代理配置：

```javascript
'/v1': {
  target: 'http://localhost:8000',  // ← 修改这里为你的 AI 服务器
  changeOrigin: true,
  secure: false
}
```

**常见配置示例：**

- OpenAI 官方 API: `https://api.openai.com`
- 本地 Ollama: `http://localhost:11434`
- vLLM 服务器: `http://localhost:8000`
- LM Studio: `http://localhost:1234`

### 步骤 2: 重启开发服务器

```bash
# 停止当前 Vite 服务器 (按 Ctrl+C)

# 重新启动
cd /hpc2hdd/home/mchen650/AgentGym/env-visualization
npm run dev
```

### 步骤 3: 清除浏览器缓存

1. 打开浏览器开发者工具 (F12)
2. 在 Network 标签下，右键点击刷新按钮
3. 选择 "Empty Cache and Hard Reload" (清空缓存并硬性重新加载)

### 步骤 4: 验证修复

重新操作 TextCraft 环境，检查控制台：

✅ **应该看到：**

```
✅ AI Service initialized with model: qwen-flash-2025-07-28
🎯 AI API response received: ...
✅ Auto action executed: craft ...
```

❌ **不应该看到：**

```
❌ Error in generateFromConversation: Error: AI API request failed: 404 Not Found
[Vue warn]: Component emitted event "state-processed" ...
❌ Failed to reset environment: TypeError: Cannot read properties of undefined
```

---

## 额外的调试技巧

### 查看 AI 请求详情

在浏览器开发者工具的 Network 标签：

1. 刷新页面
2. 执行一个自动操作
3. 查找 `/v1/chat/completions` 请求
4. 检查：
   - Status Code 应该是 200 (不是 404)
   - Request Headers 包含正确的内容
   - Response 包含 AI 生成的动作

### 查看代理是否工作

```bash
# 启动 Vite 时应该看到代理配置
npm run dev

# 输出中应该包含：
# proxy /v1 -> http://localhost:8000
```

### 如果 AI API 仍然失败

1. 检查 AI 服务器是否正在运行：

   ```bash
   curl http://localhost:8000/v1/models
   ```

2. 检查 AI 服务器日志是否收到请求

3. 验证 API 端点格式是否符合 OpenAI API 规范

---

## 技术细节

### 为什么需要代理？

- 前端运行在 `localhost:5173`
- AI 服务器运行在不同的端口（如 `localhost:8000`）
- 浏览器的 CORS 策略会阻止跨域请求
- Vite 代理在开发服务器内部转发请求，绕过 CORS 限制

### baseUrl 为空的设计

```javascript
// aiAgent.js
this.baseUrl = ""; // 空字符串意味着使用相对路径
```

这样设计的好处：

- 请求相对于前端服务器 (`/v1/chat/completions`)
- Vite 代理可以拦截并转发到真实的 AI 服务器
- 无需在前端代码中硬编码 AI 服务器地址
- 方便在不同环境（开发/生产）使用不同配置

### 生产环境部署

如果需要部署到生产环境，应该：

1. 设置环境变量 `VITE_AI_BASE_URL`
2. 在 `aiAgent.js` 中读取：
   ```javascript
   this.baseUrl = import.meta.env.VITE_AI_BASE_URL || "";
   ```
3. 或者使用 Nginx 反向代理

---

## 相关文件

- 修复指南: `agentenv-textcraft/FIXES.md`
- 控制台日志: `agentenv-textcraft/debug/console.log`
- Vite 配置: `env-visualization/vite.config.js`
- AI 服务: `env-visualization/src/shared/services/aiAgent.js`

---

**创建时间:** 2025-01-13  
**版本:** 1.0  
**状态:** ✅ 所有修复已应用
