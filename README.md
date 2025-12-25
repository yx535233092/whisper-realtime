# Whisper 实时语音转录 Demo

基于 OpenAI Whisper 的实时语音转录工具，支持从麦克风捕获音频并实时转换为文字。

## 环境要求

- Python 3.8+
- Conda 环境: `whisper`（安装 whisper）
- FFmpeg（已安装）

## 安装依赖

```bash
# 激活 conda 环境
conda activate whisper

# 安装依赖
pip install -r requirements.txt
```

### macOS 额外配置

在 macOS 上，可能需要安装 portaudio：

```bash
brew install portaudio
```

## 使用方法

### 基本用法

```bash
# 使用默认设置（base 模型，中文识别）
python realtime_transcribe.py
```

### 高级选项

```bash
# 使用更准确的 small 模型
python realtime_transcribe.py -m small

# 识别英语
python realtime_transcribe.py -l en

# 查看所有可用的音频设备
python realtime_transcribe.py --list-devices

# 使用指定的音频输入设备
python realtime_transcribe.py -d 1

# 调整处理间隔（秒）
python realtime_transcribe.py -i 2.0
```

### 命令行参数

| 参数             | 说明             | 默认值   |
| ---------------- | ---------------- | -------- |
| `-m, --model`    | Whisper 模型大小 | `base`   |
| `-l, --language` | 识别语言代码     | `zh`     |
| `-d, --device`   | 音频输入设备 ID  | 系统默认 |
| `-i, --interval` | 处理间隔（秒）   | `3.0`    |
| `--list-devices` | 列出音频设备     | -        |

### 可用模型

| 模型     | 速度 | 准确度 | 显存需求 |
| -------- | ---- | ------ | -------- |
| `tiny`   | 最快 | 较低   | ~1GB     |
| `base`   | 快速 | 一般   | ~1GB     |
| `small`  | 较慢 | 较高   | ~2GB     |
| `medium` | 慢   | 高     | ~5GB     |
| `large`  | 最慢 | 最高   | ~10GB    |

### 支持的语言

常用语言代码：

- `zh` - 中文
- `en` - 英语
- `ja` - 日语
- `ko` - 韩语
- `de` - 德语
- `fr` - 法语
- `es` - 西班牙语

## 运行示例

```
🔄 正在加载 Whisper 模型: base...
✅ 模型加载完成！

🎙️ 使用默认输入设备: MacBook Air Microphone
📊 采样率: 16000 Hz
⏱️ 处理间隔: 3.0 秒
🌐 识别语言: zh

══════════════════════════════════════════════════
  🎬 开始实时语音转录 - 按 Ctrl+C 停止
══════════════════════════════════════════════════

🎤 [14:30:15] 你好，这是一个实时语音转录的测试。
──────────────────────────────────────────────────

🎤 [14:30:18] 现在我正在说话，看看能不能识别出来。
──────────────────────────────────────────────────
```

## 停止运行

按 `Ctrl+C` 停止实时转录。

## 注意事项

1. 首次运行时会自动下载 Whisper 模型，请确保网络连接正常
2. 建议在安静的环境中使用，以获得更好的识别效果
3. 如果识别延迟较高，可以尝试使用更小的模型（如 `tiny`）
4. 处理间隔越短，实时性越好，但可能会增加 CPU 负载
