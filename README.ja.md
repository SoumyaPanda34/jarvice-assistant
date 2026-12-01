# Jarvice（ジャーヴィス）

**Windows 10/11 向けのオフライン優先の音声アシスタントです。**「Hey Jarvis」と話しかける（または `Ctrl+Alt+J` を押す）と、
アプリの起動、音楽の再生、リマインダーの設定、システム設定の変更、簡単な質問への回答などを音声で操作できます。
音声認識とウェイクワード検出は PC 上（CPU）で実行され、音声データが外部に送信されることはありません。

English version: [README.md](README.md)

> 評価用に公開しているポートフォリオ作品です。ライセンスは [LICENSE](LICENSE)（All rights reserved）をご確認ください。

---

## 主な機能

| 分野 | 内容 |
|---|---|
| **ウェイクワード／ホットキー** | openWakeWord（ONNX）による「Hey Jarvis」検出。自動ゲイン調整と誤検出防止の検証処理付き。グローバルホットキー `Ctrl+Alt+J` でも起動できます。 |
| **ローカル音声認識** | faster-whisper `base.en`（CPU・int8）と Silero VAD による発話区間検出。曲名用に GPU での追加認識（`large-v3-turbo`）も選択可能。 |
| **自然な音声合成** | edge-tts のニューラル音声（`en-GB-SoniaNeural`）をストリーミング再生。フレーズキャッシュ付きで、オフライン時は Windows 標準音声（pyttsx3）に自動切り替え。 |
| **インテントルーター** | ホワイトリスト方式のツール実行（引数の厳密な検証と監査ログ付き）。聞き返し（「どれですか？」）を含む複数ターンの会話、複数コマンドの連結（「今何時？それとアラームは？」）、ノイズの多い認識結果に対するあいまい・発音ベースのマッチングに対応。 |
| **LLM フォールバック（任意）** | 一致しなかった発話は Google Gemini またはローカルの Ollama に回せます。安全機構により、LLM からはシャットダウン・アプリ終了・インストールなどの破壊的操作を実行できません（直接の音声コマンドと「yes」の確認が必須）。 |
| **ツール** | アプリ（スタートメニューの索引、起動・終了、保護プロセス）、電源（既定はドライラン）、音量／明るさ／Wi-Fi／Bluetooth／テーマ、リマインダー／アラーム／タイマー、音楽（Spotify デスクトップ／Web API・PKCE 認証、YouTube へのフォールバック）、winget によるインストール、Web 検索、天気、スクリーンショット。 |
| **パーソナル学習** | 教えた情報を記憶（パスワード等の機密情報は保存しません）、独自の音声ルーチン（「when I say study mode, ...」、安全チェック付き）の実行、聞き間違いの訂正（「no, I said Arijit」）からの学習、利用習慣に基づくリマインドやショートカットの提案。勝手に操作を実行することはなく、データはすべてローカルの SQLite に保存されます。 |
| **デスクトップ UI** | 画面上部に浮かぶ「アイランド」型オーバーレイ（Win32 レイヤードウィンドウ、垂直同期の 60 fps）。待機中のピルから、聞き取り中のドーム、返答カードへと滑らかに変形します。 |
| **常駐アプリ** | システムトレイアイコン、コンソール非表示、Windows 起動時の自動起動（ユーザー単位のレジストリ）、多重起動防止、そして**ゲームモード**（全画面ゲーム中はマイクを解放し、音声モデルをメモリから解放）。 |
| **配布** | PyInstaller による「Lite」版（約 250 MB の ZIP、CPU のみ、モデル同梱）、Inno Setup によるユーザー単位のインストーラー、初回セットアップウィザード、実際の EXE に対する 10 項目のスモークテスト。 |

## 構成

```
jarvice/
  audio/     マイク入力と VAD・ウェイクワード・音声認識・音声合成・聞き取り中の音楽音量調整
  brain/     インテントルーター（安全ルール）・コマンド連結・会話状態・ツール登録・会話ループ・LLM・パーソナル学習
  tools/     アプリ・電源・音楽（Spotify/YouTube）・設定・リマインダー・インストーラー・基本機能
  ui/        overlay.py（ctypes のみで実装した Win32 オーバーレイ、PIL/numpy による描画）
  system/    トレイ・ゲームモード・自動起動・多重起動防止・バックグラウンド動作
  main.py    CLI とボイスループ · onboarding.py（セットアップ）· paths.py（ポータブル／インストール版のデータ管理）
packaging/   PyInstaller 設定、トレイ起動用スタブ、Inno Setup スクリプト
scripts/     ビルド（プライバシースキャン・ZIP/SHA256 付き）、スモークテスト、モデル取得、ベンチマーク
tests/       pytest によるテスト 540 件（すべてフェイクを使用し、実際のネットワーク・レジストリ・マイク・システム設定には触れません）
```

設計方針:
- **安全性を最優先**：すべての操作は登録済みツールとして引数を検証してから実行します。破壊的な操作には明示的な確認が必要で、電源操作は既定でドライランです。
- **オフライン優先**：インターネットを使うのは、オンライン音声、依頼された Web 検索、音楽、任意の LLM のみです。
- **UI に追加ライブラリ不要**：トレイ・オーバーレイ・ウィンドウ処理は `ctypes` で Win32 API を直接呼び出して実装しています。
- **個人データはコードに含めない**：設定はリポジトリ外のユーザー専用 `user_config.yaml` に保存します。

## ソースからの実行

必要環境：Windows 10/11（64 ビット）、**Python 3.12**、マイク

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe scripts\fetch_models.py      # base.en とウェイクワードのモデルを取得（約 150 MB）
.\.venv\Scripts\python.exe -m jarvice                   # 初回起動時に簡単なセットアップが開きます
```

その他のモード:

```powershell
.\.venv\Scripts\python.exe -m jarvice --text            # 音声の代わりにキーボード入力
.\.venv\Scripts\python.exe -m jarvice --check-models    # 全モデルのオフライン自己診断
.\.venv\Scripts\python.exe -m jarvice --overlay-demo    # オーバーレイのプレビュー
.\.venv\Scripts\pythonw.exe JarviceTray.pyw             # トレイモード（コンソールなし）
.\.venv\Scripts\python.exe -m pytest -q                 # テストの実行
```

音声コマンドは現在英語に対応しています（例：「what time is it」「open notepad」「play Believer」「set a timer for 5 minutes」「pause listening」）。

## Lite 版のビルド

```powershell
py -3.12 -m venv .venv-lite
.\.venv-lite\Scripts\python.exe -m pip install -r requirements-build.txt
.\.venv-lite\Scripts\python.exe scripts\build_lite.py --smoke
```

`dist\Jarvice\`（コンソール版 `Jarvice.exe` とトレイ版 `JarviceTray.exe`）、`SHA256SUMS.txt` 付きのポータブル ZIP、
そして Inno Setup 6 がインストールされていればインストーラーが生成されます。

## 使用技術

Python 3.12 · faster-whisper / CTranslate2 · openWakeWord · Silero VAD · ONNX Runtime · edge-tts · pyttsx3 ·
sounddevice · rapidfuzz · APScheduler · spotipy · Pillow · numpy · psutil · PyInstaller · Inno Setup · pytest

## ライセンス

Copyright © 2026 Soumyadeep Panda. All rights reserved.
ソースコードは閲覧・評価目的でのみ公開しています。詳細は [LICENSE](LICENSE) をご覧ください。
