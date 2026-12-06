# Week 9：Function Calling、ReAct、Skills 與動態程式生成

狀態：**實作及 CPU 檢查完成；模型實驗執行中（裝置與精度以 runtime／trace 記錄為準），尚未宣稱整份作業完成。**

課程 PDF 第 98–100 頁為三份作業依據；原資料夾只有兩張作業截圖，第三份已從 PDF 核對。所有實作、模型下載、推論、影像與語音處理、報告渲染均在主機 91 進行。

## 作業一：五個 Function 與六組比較
先導測試保留於 [pilot_v1](results/pilot_v1/manifest.json)：前五次完成測試皆未通過，第六次中斷。觀察到捏造 SKU 與照抄不在工具選單內的範例工具。正式比較統一加入 SKU／城市／折扣碼 enum、購物籃結構及簡明錯誤回饋，few-shot 改為兩個真實工具範例；這是以先導資料改良介面後的同一組任務比較，不是獨立測試集的泛化估計。
情境為虛構文具／電腦周邊商店，價格不是即時商品報價。五個工具為查價格、查庫存、算小計、折扣、運費。任務 A：3 本筆記本＋2 支筆，STUDENT10，寄新竹，標準答案 458 TWD。任務 B：請求 3 SSD＋4 鍵盤，僅買有庫存數量（3＋2），STUDENT10，寄台北，標準答案 3510 TWD。

[五個函數的實際回傳截圖](results/screenshots/text_functions.png) · [原始 JSON](results/text_function_calls.json)

兩個模型：Qwen2.5-3B-Instruct、Qwen3-4B（關閉 thinking）。三種提示：zero-shot ReAct、few-shot ReAct、plan-and-verify ReAct。每格含 2 任務 × 2 問法，總計 24 次；greedy decoding，模型選擇每一步工具，回傳觀察後再決策。記錄簡短決策理由、Action、Observation，不把內部思考鏈當作證據。

| 模型 | 提示 | 成功／4 | 平均秒數 | 工具錯誤數 |
|---|---|---:|---:|---:|
|Qwen2.5-3B-Instruct|zero_shot|待執行|—|—|
|Qwen2.5-3B-Instruct|few_shot|待執行|—|—|
|Qwen2.5-3B-Instruct|plan_verify|待執行|—|—|
|Qwen3-4B|zero_shot|待執行|—|—|
|Qwen3-4B|few_shot|待執行|—|—|
|Qwen3-4B|plan_verify|待執行|—|—|

## 作業二：影像、快取與語音
前八個工具：inspect_image、resize_image、crop_image、grayscale_image、edge_image、color_histogram、match_features、stitch_images。第九個 acquire_photo 下載 OpenCV 的真實 boat1／boat2 相片；第十與十一個為本機 Piper TTS、faster-whisper STT。與作業一的五個商店工具完全不同。

[影像工具回傳截圖](results/screenshots/image_functions.png) · [原始 JSON](results/image_function_calls.json)

![拼接結果預覽](results/previews/panorama.jpg)

方法：SIFT 特徵、0.72 ratio test、RANSAC homography、透視變換、distance feather blending。完整原圖為 3888×2592。實際兩圖配對 557，內點 425，內點比例 0.76302，重投影誤差中位數 0.3254 px，輸出 5442×3009；有黑色外框及可能的視差／接縫，不把它視為完美全景。

### 語音介面
本機英語 TTS／STT；測試輸入為合成語音，並非真人麥克風錄音。語音辨識文字交給同一個 Agent 選擇影像工具，再把結果轉成語音。支援 WAV 檔案對話；沒有宣稱已測試即時麥克風或中文辨識。
完整 Agent 語音對話待模型實驗；目前 CPU smoke test 已通過，見 [CPU 檢查](results/cpu_checks.json) 與 [測試語音](results/audio/smoke_command.wav)。

## 作業三：Skills 與自主產生程式碼
[panorama-workflow](skills/panorama-workflow/SKILL.md) 說明拼接及品質檢查；[image-quality-audit](skills/image-quality-audit/SKILL.md) 指導量化影像分析，並明確指出現有工具缺少紅色分割及質心標記。
本作業使用開源本機 Qwen Agent 測試兩個 Skill。Skill 是按需讀取的文件，不是假裝成已執行的程式。進階 Agent 的每步 trace 都記錄完整 14 個候選：2 Skills、11 Functions、generate_code；final 為停止動作。
紅色區域任務使用已知幾何的合成影像。模型讀 Skill 後自行產生 Python，實際在 bubblewrap 執行：無網路、輸入唯讀、輸出限定、CPU／記憶體／時間限制。生成程式、stdout、stderr、mask 與 overlay 均保留。驗證用的 ground truth 不暴露於生成程式的 /input。

## 重現與驗證
見 [README](README.md)。[結果驗證](results/verification.json)、[CPU 檢查](results/cpu_checks.json)、[GPU 使用紀錄](results/gpu_guard.jsonl)、[模型 commit](results/model_revisions.json)。

## 期末構想表單
使用者於 2026-12-06 表示已手動完成期末構想表單，並要求跳過。此項不再列為本任務未完成事項。[先前準備的參考構想](FINAL_PROJECT_IDEA.md) 不代表實際填表內容。

## 參考與資料來源
- [ReAct 論文](https://arxiv.org/abs/2210.03629)
- [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct)
- [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B)
- [OpenCV 測試影像](https://github.com/opencv/opencv_extra/tree/4.x/testdata/stitching)；工具回傳保留來源 URL 與 SHA-256。
- [Piper voice](https://huggingface.co/rhasspy/piper-voices/tree/main/en/en_US/lessac/medium)
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper)
