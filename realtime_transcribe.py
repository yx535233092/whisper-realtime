#!/usr/bin/env python3
"""
实时语音转录 Demo
使用 OpenAI Whisper 进行实时语音识别
"""

import argparse
import io
import queue
import sys
import threading
import time
from datetime import datetime

import numpy as np
import sounddevice as sd
import whisper
from scipy.io import wavfile


class RealtimeTranscriber:
    """实时语音转录器"""

    def __init__(
        self,
        model_name: str = "base",
        language: str = "zh",
        sample_rate: int = 16000,
        block_duration: float = 0.5,  # 每个音频块的时长（秒）
        process_interval: float = 3.0,  # 处理间隔（秒）
        silence_threshold: float = 0.01,  # 静音阈值
    ):
        self.model_name = model_name
        self.language = language
        self.sample_rate = sample_rate
        self.block_duration = block_duration
        self.process_interval = process_interval
        self.silence_threshold = silence_threshold

        # 音频缓冲区
        self.audio_buffer = []
        self.audio_queue = queue.Queue()

        # 控制标志
        self.is_running = False
        self.processing_lock = threading.Lock()

        # 加载模型
        print(f"🔄 正在加载 Whisper 模型: {model_name}...")
        self.model = whisper.load_model(model_name)
        print(f"✅ 模型加载完成！")

    def audio_callback(self, indata, frames, time_info, status):
        """音频输入回调函数"""
        if status:
            print(f"⚠️ 音频状态: {status}", file=sys.stderr)
        # 将音频数据放入队列
        self.audio_queue.put(indata.copy())

    def process_audio_queue(self):
        """处理音频队列，将数据添加到缓冲区"""
        while self.is_running:
            try:
                data = self.audio_queue.get(timeout=0.1)
                with self.processing_lock:
                    self.audio_buffer.append(data)
            except queue.Empty:
                continue

    def get_audio_level(self, audio_data: np.ndarray) -> float:
        """计算音频电平"""
        return np.sqrt(np.mean(audio_data**2))

    def transcribe_buffer(self):
        """转录缓冲区中的音频"""
        with self.processing_lock:
            if not self.audio_buffer:
                return None

            # 合并所有音频数据
            audio_data = np.concatenate(self.audio_buffer, axis=0).flatten()

            # 检查是否是静音
            audio_level = self.get_audio_level(audio_data)
            if audio_level < self.silence_threshold:
                self.audio_buffer.clear()
                return None

            # 保留最后一小段音频用于上下文连续性
            overlap_samples = int(self.sample_rate * 0.5)
            if len(audio_data) > overlap_samples:
                # 清空缓冲区，但保留一小段重叠
                self.audio_buffer.clear()

        # 确保音频数据类型正确
        audio_data = audio_data.astype(np.float32)

        # 使用 Whisper 转录
        try:
            result = self.model.transcribe(
                audio_data,
                language=self.language,
                fp16=False,  # 在 CPU 上使用 fp32
                initial_prompt="以下是普通话的句子。",  # 提示词帮助识别中文
            )
            return result["text"].strip()
        except Exception as e:
            print(f"❌ 转录错误: {e}", file=sys.stderr)
            return None

    def transcription_loop(self):
        """转录循环"""
        last_process_time = time.time()

        while self.is_running:
            current_time = time.time()

            # 检查是否到达处理间隔
            if current_time - last_process_time >= self.process_interval:
                text = self.transcribe_buffer()
                if text:
                    timestamp = datetime.now().strftime("%H:%M:%S")
                    print(f"\n🎤 [{timestamp}] {text}")
                    print("─" * 50)

                last_process_time = current_time

            time.sleep(0.1)

    def list_audio_devices(self):
        """列出可用的音频设备"""
        print("\n📱 可用的音频输入设备:")
        print("─" * 50)
        devices = sd.query_devices()
        for i, device in enumerate(devices):
            if device["max_input_channels"] > 0:
                default_mark = "  ← 默认" if i == sd.default.device[0] else ""
                print(f"  [{i}] {device['name']}{default_mark}")
        print("─" * 50)

    def start(self, device: int = None):
        """开始实时转录"""
        self.is_running = True

        # 显示设备信息
        if device is None:
            device_info = sd.query_devices(kind="input")
            print(f"\n🎙️ 使用默认输入设备: {device_info['name']}")
        else:
            device_info = sd.query_devices(device)
            print(f"\n🎙️ 使用输入设备: {device_info['name']}")

        print(f"📊 采样率: {self.sample_rate} Hz")
        print(f"⏱️ 处理间隔: {self.process_interval} 秒")
        print(f"🌐 识别语言: {self.language}")
        print("\n" + "═" * 50)
        print("  🎬 开始实时语音转录 - 按 Ctrl+C 停止")
        print("═" * 50 + "\n")

        # 启动音频处理线程
        queue_thread = threading.Thread(target=self.process_audio_queue)
        queue_thread.daemon = True
        queue_thread.start()

        # 启动转录线程
        transcription_thread = threading.Thread(target=self.transcription_loop)
        transcription_thread.daemon = True
        transcription_thread.start()

        # 开始音频流
        block_size = int(self.sample_rate * self.block_duration)
        try:
            with sd.InputStream(
                device=device,
                samplerate=self.sample_rate,
                channels=1,
                dtype=np.float32,
                blocksize=block_size,
                callback=self.audio_callback,
            ):
                while self.is_running:
                    time.sleep(0.1)
        except KeyboardInterrupt:
            print("\n\n👋 正在停止...")
        except Exception as e:
            print(f"\n❌ 错误: {e}")
        finally:
            self.stop()

    def stop(self):
        """停止转录"""
        self.is_running = False
        print("✅ 转录已停止")


def main():
    parser = argparse.ArgumentParser(
        description="实时语音转录 Demo",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python realtime_transcribe.py                    # 使用默认设置
  python realtime_transcribe.py -m small           # 使用 small 模型（更准确）
  python realtime_transcribe.py -l en              # 识别英语
  python realtime_transcribe.py --list-devices     # 列出音频设备
  python realtime_transcribe.py -d 1               # 使用指定的输入设备

可用的 Whisper 模型:
  tiny    - 最快，准确度较低（~1GB VRAM）
  base    - 快速，准确度一般（~1GB VRAM）← 默认
  small   - 较慢，准确度较高（~2GB VRAM）
  medium  - 慢，准确度高（~5GB VRAM）
  large   - 最慢，准确度最高（~10GB VRAM）
        """,
    )

    parser.add_argument(
        "-m",
        "--model",
        type=str,
        default="base",
        choices=["tiny", "base", "small", "medium", "large"],
        help="Whisper 模型大小 (默认: base)",
    )

    parser.add_argument(
        "-l",
        "--language",
        type=str,
        default="zh",
        help="识别语言代码，如 zh(中文), en(英语), ja(日语) 等 (默认: zh)",
    )

    parser.add_argument(
        "-d",
        "--device",
        type=int,
        default=None,
        help="音频输入设备ID (默认: 系统默认设备)",
    )

    parser.add_argument(
        "-i",
        "--interval",
        type=float,
        default=3.0,
        help="处理间隔秒数 (默认: 3.0)",
    )

    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="列出所有可用的音频输入设备",
    )

    args = parser.parse_args()

    # 创建转录器实例
    transcriber = RealtimeTranscriber(
        model_name=args.model,
        language=args.language,
        process_interval=args.interval,
    )

    # 如果只是列出设备
    if args.list_devices:
        transcriber.list_audio_devices()
        return

    # 开始转录
    try:
        transcriber.start(device=args.device)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

