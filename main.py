import soundcard as sc
import soundfile as sf
import numpy as np
import dotenv
import os
import requests
import time
import queue
import threading
from scipy import signal
from audio_preprocess import trim_silence, zero_mean

# 一致度の閾値（0.0〜1.0の範囲で調整）
THRESHOLD = 0.5

# 計算周期
PROCESS_INTERVAL = 0.4

# 音声データを受け渡すためのキュー
audio_queue = queue.Queue()

# envを読む
dotenv.load_dotenv()
WEBHOOK_URL = os.getenv("WEBHOOK_URL")
USER_ID = os.getenv("USER_ID")

class Debugger:
    def __init__(self):
        self.start_time = time.time()
        self.last_time = self.start_time
        self.max_corr = 0.0
        self.corr_times = 0

    def log(self, corr):
        current_time = time.time()
        elapsed = current_time - self.last_time
        if corr > self.max_corr:
            self.max_corr = corr
        self.corr_times += 1
        if elapsed > 10.0:  # lastから10秒以上経過している場合にログを出す
            total_elapsed = current_time - self.start_time
            message  = f"Report"
            message += f" | Total elapsed: {elapsed:.2f}s"
            message += f" | Max Correlation: {self.max_corr:.4f}"
            message += f" | Calculated total {self.corr_times} correlations"
            print(message)
            self.last_time = current_time
            self.max_corr = 0.0
d = Debugger()

# --- Discord通知を送る関数 ---
def send_discord_notification():
    if not WEBHOOK_URL:
        print("WEBHOOK_URL is not set")
        return
    if not USER_ID:
        print("USER_ID is not set")
        return

    user_id = "".join(ch for ch in USER_ID if ch.isdigit())
    if not user_id:
        print("USER_ID does not contain digits")
        return

    data = {
        "content": f"<@{user_id}> マッチしたよ！",
        "username": "Apex音声通知Bot",
        "allowed_mentions": {"users": [user_id], "parse": []},
    }
    try:
        response = requests.post(WEBHOOK_URL, json=data, timeout=10)
        if not response.ok:
            print(f"Discord webhook failed: {response.status_code} {response.text}")
    except requests.RequestException as exc:
        print(f"Discord webhook error: {exc}")

# --- レコーダースレッド  ---
def audio_recorder(sample_rate, frames):
    speaker = sc.default_speaker()
    mic = sc.get_microphone(speaker.name, include_loopback=True)
    
    print("録音スレッドを開始しました。")
    with mic.recorder(samplerate=sample_rate, blocksize=frames) as recorder:
        while True:
            # ここは録音するだけなので一瞬でループが回る（取りこぼしなし）
            data = recorder.record(numframes=frames)
            mono_data = np.mean(data, axis=1)
            
            # 取得した音声をキューに放り込む
            audio_queue.put(mono_data)

# --- 相関スレッド ---
def audio_processor(template_data, frames):
    template_len = len(template_data)
    template_energy = np.sum(template_data ** 2)
    audio_buffer = np.zeros(template_len + frames)
    
    print("解析スレッドを開始しました。")
    while True:
        # キューにデータが来るまで待機し、来たら取り出す
        mono_data = audio_queue.get()

        audio_buffer = np.roll(audio_buffer, -frames)
        audio_buffer[-frames:] = mono_data

        # 重い計算（correlation）はここで行う
        correlation = signal.correlate(audio_buffer, template_data, mode='valid')
        if correlation.size == 0:
            continue

        abs_corr = np.abs(correlation)
        max_index = int(np.argmax(abs_corr))
        window = audio_buffer[max_index:max_index + template_len]
        window = zero_mean(window)
        max_corr = np.abs(np.dot(window, template_data))
        norm_factor = np.sqrt(np.sum(window ** 2) * template_energy)

        similarity = max_corr / norm_factor if norm_factor > 0 else 0
        
        d.log(similarity)

        if similarity > THRESHOLD:
            print(f"マッチング音と一致！ (類似度: {similarity:.2f})")
            send_discord_notification()
            
            # 通知後はキューに溜まった古い音声を一旦クリアする（誤爆防止）
            with audio_queue.mutex:
                audio_queue.queue.clear()
            print("スリープ開始...")
            time.sleep(10)  # 連続通知を防止するために少し待つ
            print("解析再開")

def main():
    template_data, template_sr = sf.read('wave/match.wav')
    if template_data.ndim > 1:
        template_data = np.mean(template_data, axis=1)

    template_data = trim_silence(template_data, template_sr)
    template_data = zero_mean(template_data)
    if template_data.size == 0:
        raise ValueError("match.wav is silent after trimming")

    # 処理負荷を下げるために0.5秒分を1フレームとする
    FRAMES = int(template_sr * PROCESS_INTERVAL)

    # 録音スレッドを裏側で起動
    recorder_thread = threading.Thread(
        target=audio_recorder, 
        args=(template_sr, FRAMES),
        daemon=True # メインプログラム終了時に道連れで終了させる
    )
    recorder_thread.start()

    # メインスレッドで解析処理を実行
    audio_processor(template_data, FRAMES)

if __name__ == "__main__":
    main()