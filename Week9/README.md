# Week 9 — LLM / 多模態 AI Agent
**目前狀態：因主機 CUDA 驅動無法初始化，模型實驗改於 91 的 CPU 執行（8 執行緒、float32、GPU 可見數為 0）。其餘實作及 CPU 工具檢查已完成，追蹤持續至全部驗證與上傳完成。**

三份作業依課程 PDF 第 98–100 頁實作。所有程式、環境、模型與測試位於 **91**：
`/home/sysu/MMIP_Week9_20261206/Week9`。此 repository 僅收錄程式、可審閱證據與報告，不包含模型權重。

- [作業報告與逐項結果](REPORT.md)
- [作業一：五個工具](src/text_tools.py)、[24 次實驗與評分](scripts/run_experiments.py)
- [作業二：11 個影像／語音工具](src/image_tools.py)、[ReAct 與快取](src/agent.py)
- [作業三：兩個 Skills](skills)、[生成程式隔離執行](src/sandbox.py)
- [期末構想草稿](FINAL_PROJECT_IDEA.md)：使用者已自行完成課程表單，本任務跳過。
- [CPU 工具回傳截圖](results/screenshots/text_functions.png)、[影像回傳截圖](results/screenshots/image_functions.png)

## 執行
Python 3.11，Linux；系統需有 bubblewrap 與 FFmpeg。91 使用獨立 venv，繼承既有 PyTorch 環境；精確套件清單見 requirements-lock.txt。

```bash
python -m venv --system-site-packages .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m playwright install chromium
python scripts/prepare_models.py
python scripts/cpu_evidence.py
python scripts/cpu_checks.py
python scripts/gpu_guard.py python scripts/run_experiments.py all
python scripts/verify_results.py
python scripts/build_report.py
```

CPU 步驟不使用顯卡。gpu_guard 透過 NVML 逐一檢查 PCI 裝置的程序、顯存及使用率，只選一張無運算程序、顯存 ≤100 MiB、使用率 0% 的 GPU；再檢查一次後以 UUID 設定 CUDA_VISIBLE_DEVICES。全部忙碌就等待，每 60 秒重試。若同卡出現其他程序，僅終止自己的程序並讓出 GPU。無法替其他使用者做系統層級保留，但會以程序監控降低競用風險。91 名稱為 3090×8；本次 nvidia-smi 實際只列出 7 張。

中斷重跑時會沿用已完成的文字實驗 trace；多模態比較可單獨執行：
`python scripts/gpu_guard.py python scripts/run_experiments.py multimodal`。

## 證據與限制
- 五個商店 Function 的資料是明確定義的教學資料，非真實報價。
- 每個模型／提示組合測 4 個案例，共 24 次；保留失敗及原始回傳。
- 影像是線上取得的真實照片，紅色 mask 的驗證圖為可控合成圖。
- 語音示範使用合成英語 WAV 作為輸入；未聲稱測過真人、中文或即時麥克風。
- ReAct 紀錄含短決策摘要、Action、Observation 與實際產物，不要求或展示私有思考鏈。
- 大型原始照片與完整解析度 PNG 可用 cpu_evidence.py 在 91 重建；GitHub 以 JPEG 預覽與 JSON 雜湊佐證。所有完整原始產物保留在 91。
- 完成判定以 results/verification.json 的檢查為準；期末表單獨立記錄提交狀態，草稿不等於提交。

## WAV 多輪對話
將語音 WAV 放入 data/，每次透過 GPU guard 執行一輪，讀取同一份 history 以保留對話脈絡：

```bash
python scripts/gpu_guard.py python scripts/voice_chat.py --audio data/request.wav
```

回覆 WAV 與對話歷史存於 results/。模型一次只處理一輪後釋放 GPU。

GPU 查詢失敗（例如驅動回報 Unknown Error）、逾時或不完整時，guard 記錄錯誤並等待，絕不視為空閒；若自己的運算中失去程序資訊，會停止自己的工作後重試。2026-12-06 已針對實際發生的驅動查詢錯誤完成 5 項 CPU 回歸檢查：`python scripts/test_gpu_guard.py`。

若某張卡故障，僅排除無法完整讀取的裝置，其餘卡須通過獨立 NVML 查詢與二次確認。顯存以 NVML v2 的實際 used 計算，排除 driver reserved；僅忽略 gdm 的 Xorg 系統顯示程序且其配置須 ≤16 MiB，其他繪圖或運算程序一律視為忙碌。

CPU 模式可直接執行，仍在同一台 91，明確隱藏所有 GPU：

```bash
CUDA_VISIBLE_DEVICES="" MMIP_DEVICE=cpu OMP_NUM_THREADS=8 python scripts/run_experiments.py all
```

本次最終比較若採 CPU，兩個模型與三種提示皆統一 float32、8 執行緒；不將 CPU 延遲稱為 RTX 3090 效能。
