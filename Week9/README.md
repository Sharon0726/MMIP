# Week 9 — LLM 與多模態 AI Agent

**已完成：由 91 搬至 161 的一般帳號 shinyi，三份作業的程式、實驗及報告均已完成，33 項結果檢查全部通過。期末表單依指示跳過。**

三份作業依課程 PDF 第 98–100 頁實作。初始程式、24 次文字比較與主要影像／快取／語音展示在 **91** 完成；使用者指定改至 **161** 後，剩餘實作、補測與報告渲染在 `/home/shinyi/MMIP_Week9_20261207/Week9` 完成。本機只負責傳輸、檢視與 GitHub 上傳。

- [完整報告：六組比較、真實 ReAct 與功能結果](REPORT.md)
- [結果驗證](results/verification.json) · [91 執行環境](results/runtime.json) · [161 補測環境](results/runtime_161.json)
- [五個商店 Functions](src/text_tools.py) · [11 個影像／語音 Functions](src/image_tools.py)
- [兩個 Skills](skills) · [原生工具 Agent](src/native_agent.py) · [生成程式隔離執行](src/sandbox.py)
- [五函數截圖](results/screenshots/text_functions.png) · [影像函數截圖](results/screenshots/image_functions.png) · [六組比較截圖](results/screenshots/model_comparison.png)
- [快取截圖](results/screenshots/cache_evidence.png) · [語音截圖](results/screenshots/voice_evidence.png) · [Skill 執行截圖](results/screenshots/skill_evidence.png)

## 實驗結果與界線

文字比較固定為 2 模型 × 3 提示 × 2 任務 × 2 問法，共 24 次。Qwen2.5-3B 為 **0/12**，Qwen3-4B 為 **8/12**；後者 zero-shot、few-shot、plan-and-verify 各為 **3/4、1/4、4/4**。這些原始分數及 trace 保留並以 SHA-256 凍結，未為了改善結果而重跑。報告逐組分析成功與失敗，不把小樣本及自訂 JSON 協定結果解讀成一般模型排名。

91 因 CUDA 初始化故障，採 CPU、float32、8 執行緒、0 張 GPU。161 的最後 Skill 補測使用 RTX 4060 Ti 16GB、float16 及 Qwen 原生 Hermes 工具格式。這是獨立功能修復，不併入六組比較；每份 trace 保留實際提示、工具選單、原始回應、觀察及產物。

- [先導 v1](results/pilot_v1/manifest.json)
- [原多模態失敗](results/multimodal_v2_attempt/manifest.json)
- [自訂 JSON 完成條件補測失敗](results/multimodal_contract_attempt/manifest.json)
- [原生 Skill 首次失敗](results/traces/skill_codegen.json)
- [暫停時的縮排失敗](results/traces/skill_codegen_checked.json)
- [161 首次計數失敗](results/traces/skill_codegen_161_20261207T071642_208462Z.json)
- [最後補測 trace 選擇紀錄](results/skill_codegen_selection.json)

期末構想表單已由使用者手動完成，依指示跳過。[參考草稿](FINAL_PROJECT_IDEA.md) 不代表使用者實際填表內容。

最後的模型生成程式在收到實際錯誤回饋後自行修復：mask 與參考的 IoU 為 **1.0**、紅色像素 **8000**、質心 **[89.5, 99.5]**，並產生可見的綠色標記。成功 trace 共 7 個決策步驟，每步都有完整 14 個選項；先前失敗同樣保留。

## 環境與重現

Linux、Python 3.10/3.11、bubblewrap。91 的原環境見 [requirements-lock.txt](requirements-lock.txt)；161 使用與驅動相容的 PyTorch 2.6.0+cu124，精確版本見 [requirements-161-lock.txt](requirements-161-lock.txt)。安裝僅使用一般帳號的獨立 venv。模型下載固定 [兩個原始 revision](results/model_revisions.json)，不包含於 GitHub。

```bash
python3 -m venv ../.venv
source ../.venv/bin/activate
pip install -r requirements-161.txt
python -m playwright install chromium
python scripts/prepare_models.py
```

原始 CPU 比較在新的工作副本重現；runner 會沿用已完成的 trace，因此要保留本次證據並另開副本：

```bash
export CUDA_VISIBLE_DEVICES=""
export MMIP_DEVICE=cpu
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
python scripts/cpu_evidence.py
python scripts/cpu_checks.py
python scripts/run_experiments.py all
python scripts/run_multimodal_recovery.py
```

161 已搬移環境的最後補測入口：

```bash
CUDA_VISIBLE_DEVICES="" ../.venv/bin/python scripts/check_environment_161.py
../.venv/bin/python scripts/finalize_161.py
```

`finalize_161.py` 先透過 GPU guard 選一張空閒卡，執行帶唯一 run_id 的 `run_skill_repair_161.py`，釋放 GPU 後才驗證、渲染報告。生成程式是在模型讀到 Skill 觀察的後續回合產生，於無網路、輸入唯讀、輸出隔離且有 CPU／記憶體／時間限制的 bubblewrap 中實際執行。

## 顯卡使用規則

最多一張 GPU。啟動前兩次檢查程序、顯存與使用率；全部忙碌或資料不完整時等待。運算中若出現其他程序，僅停止自己的程序並讓出顯卡；guard 中斷時也會清理自己啟動的工作。

161 的少量背景顯存屬 gdm 系統登入畫面。只有 [本次核對紀錄](results/gdm_baseline_161.json) 中 GPU UUID、主機、PID、啟動時間、UID、執行檔與低顯存上限都一致的程序能列為基準，其他使用者的繪圖程序仍視為忙碌。這份紀錄不能直接套到其他主機或重開機後；須重新核對實際狀態。這不是系統層級的獨佔保留，因此仍持續監控競用。

[161 GPU 監控](results/gpu_guard_161.jsonl) · [環境與保護檢查](results/environment_161_checks.json) · [91 原始 GPU 故障紀錄](results/gpu_guard.jsonl)

## 證據與限制

五個商店工具使用明確定義的教學價格。影像拼接照片來自 OpenCV 公開測試資料，回傳中保留 URL 與 SHA-256；紅色區域為可控合成圖，驗證 ground truth 不暴露於生成程式輸入。

語音驗證使用合成英語 WAV，完成 STT → 工具 Agent → TTS → 回覆 STT 的單輪流程，未聲稱驗證真人、中文、即時麥克風或多輪品質。WAV 對話 CLI 為 `scripts/voice_chat.py`，可保留 history；若使用 GPU，必須同樣透過 guard。

大型原始照片、完整解析度拼接 PNG 與模型權重不放入 GitHub；完整作業產物保存在 161，91 的原始成果及本機備份也保留。GitHub 提供程式、JPEG 預覽、模型生成程式及 mask／overlay、WAV、完整 JSON trace、六張實際瀏覽器截圖與報告。完成判定依 [verification.json](results/verification.json)，不要求比較中的每個模型都成功。排程依使用者要求保持關閉。
