# Week 9：Function Calling、ReAct、Skills 與動態程式生成

狀態：程式與實驗已完成並通過結果驗證。

課程 PDF 第 98–100 頁為三份作業依據；原資料夾只有兩張作業截圖，第三份已從 PDF 核對。初始實作、24 次文字比較及影像／語音／快取實驗在主機 91 進行；依使用者指示搬移後，最後的 Skill 程式生成補測與報告渲染在 161 的一般帳號 shinyi 執行。本機僅負責傳輸、檢視與 GitHub 上傳。

24 次正式比較與主要影像／快取／語音展示使用 91 的 CPU、float32、8 執行緒、0 張 GPU。最後一項 Skill 生成程式補測改到 161 的 RTX 4060 Ti 16GB、float16，與原先比較分開記錄。91 的 CUDA 故障紀錄仍保留；CPU 延遲不代表 GPU 推論速度。

## 作業一：五個 Function 與六組比較
先導測試保留於 [pilot_v1](results/pilot_v1/manifest.json)：前五次完成測試皆未通過，第六次中斷。觀察到捏造 SKU 與照抄不在工具選單內的範例工具。正式比較統一加入 SKU／城市／折扣碼 enum、購物籃結構及簡明錯誤回饋，few-shot 改為兩個真實工具範例；這是以先導資料改良介面後的同一組任務比較，不是獨立測試集的泛化估計。
情境為虛構文具／電腦周邊商店，價格不是即時商品報價。五個工具為查價格、查庫存、算小計、折扣、運費。任務 A：3 本筆記本＋2 支筆，STUDENT10，寄新竹，標準答案 458 TWD。任務 B：請求 3 SSD＋4 鍵盤，僅買有庫存數量（3＋2），STUDENT10，寄台北，標準答案 3510 TWD。

[五個函數的實際回傳截圖](results/screenshots/text_functions.png) · [原始 JSON](results/text_function_calls.json)

兩個模型：Qwen2.5-3B-Instruct、Qwen3-4B（關閉 thinking）。三種提示：zero-shot ReAct、few-shot ReAct、plan-and-verify ReAct。每格含 2 任務 × 2 問法，總計 24 次；greedy decoding，模型選擇每一步工具，回傳觀察後再決策。記錄簡短決策理由、Action、Observation，不把內部思考鏈當作證據。

### 五個函數的用途

|Function|用途|本次實際回傳重點|
|---|---|---|
|`lookup_product`|查詢指定 SKU 的單價與幣別，供訂單核價。|`{"sku": "notebook", "unit_price": 120, "currency": "TWD"}`|
|`check_inventory`|回傳庫存與可購數量，處理缺貨而不超賣。|`{"sku": "keyboard", "requested": 4, "stock": 2, "available_quantity": 2, "fulfilled": false}`|
|`calculate_subtotal`|按商品與數量計算折扣前小計。|`{"subtotal": 420, "currency": "TWD", "items": [{"sku": "notebook", "quantity": 3}, {"sku": "pen", "quantity": 2}]}`|
|`apply_discount`|檢查折扣碼並計算折扣金額及折後小計。|`{"discounted_subtotal": 378.0, "discount": 42.0, "code": "STUDENT10"}`|
|`quote_shipping`|依城市與折後金額計算運費及含運總額。|`{"shipping": 80, "total": 458, "currency": "TWD"}`|

任務 A 使用查單價、小計、折扣、運費四個工具；任務 B 使用庫存、小計、折扣、運費四個工具，兩任務合計涵蓋五個函數。

### 兩種提問方式

以下原文取自正式 trace，各問法均參與六組比較：

- **stationery／問法 1**：Quote 3 notebooks and 2 pens delivered to Hsinchu with STUDENT10. Look up both unit prices, calculate the merchandise subtotal, apply the discount, then get shipping. Final answer must include numeric subtotal, discounted_subtotal, shipping and total.
- **stationery／問法 2**：I need three notebooks plus two pens. What do I pay in Hsinchu after the student ten-percent code STUDENT10? Verify both catalog prices and use the pricing tools. Return numeric subtotal, discounted_subtotal, shipping and total.
- **inventory／問法 1**：I request 3 ssd and 4 keyboard for Taipei, using STUDENT10. Check inventory for both products; buy only the available quantity of each, with no backorder. Calculate that basket and delivery. Final answer must contain numeric subtotal, discounted_subtotal, shipping, total and purchased quantities.
- **inventory／問法 2**：For Taipei, price a stock-limited purchase: three SSDs and four keyboards requested. Use check_inventory for each and reduce any shortage to available stock; apply STUDENT10 and shipping to the purchasable basket. Return numeric subtotal, discounted_subtotal, shipping, total and purchased quantities.

### 六組實測結果

| 模型 | 提示 | 成功／4 | 平均秒數 | 工具錯誤數 |
|---|---|---:|---:|---:|
|Qwen2.5-3B-Instruct|zero_shot|0/4|441.389|13|
|Qwen2.5-3B-Instruct|few_shot|0/4|682.428|0|
|Qwen2.5-3B-Instruct|plan_verify|0/4|259.95|8|
|Qwen3-4B|zero_shot|3/4|213.747|0|
|Qwen3-4B|few_shot|1/4|208.292|0|
|Qwen3-4B|plan_verify|4/4|160.613|0|

成功需同時滿足四個數值欄位與必要工具覆蓋；失敗案例保留，不重寫成成功。只有每格四個案例，結果是這份小型課堂測試，不能推論一般模型排名。

- **Qwen2.5-3B-Instruct／zero_shot**：0/4 通過，平均 441.389 秒，觀察到 13 次工具／格式錯誤。
兩個文具問法皆遇到型別或格式錯誤，例如把數字 420 輸出成字串 "420"；庫存問法一反覆計算小計直到 11 步上限，問法二雖呼叫必要工具，最後卻回報 5100，未遵循折扣與有貨數量。問題包含參數格式、停止條件與觀察整合，不只算術。

- **Qwen2.5-3B-Instruct／few_shot**：0/4 通過，平均 682.428 秒，觀察到 0 次工具／格式錯誤。
兩個第一問法都連續呼叫 lookup_product 11 次，沒有推進流程；文具第二問法只查一次價格即提早回覆，漏掉 80 元運費。範例使合法工具呼叫增加，但沒有帶來完整任務成功；耗時不能單靠單次工具呼叫是否成功判斷。

- **Qwen2.5-3B-Instruct／plan_verify**：0/4 通過，平均 259.95 秒，觀察到 8 次工具／格式錯誤。
文字上的規劃與檢查要求沒有消除格式問題。文具第一問法出現缺少 action／JSON 錯誤，第二問法漏折扣；兩個庫存問法都提早停止，其中一例 final 為空物件。這組提示對本次小模型與任務未見成功改善。

- **Qwen3-4B／zero_shot**：3/4 通過，平均 213.747 秒，觀察到 0 次工具／格式錯誤。
兩個文具問法及庫存第一問法成功；庫存第二問法連續 11 次 check_inventory 後達步數上限。這說明同一任務改寫措辭仍可能改變工具流程；格式正確且工具未報錯，也不等於任務完成。

- **Qwen3-4B／few_shot**：1/4 通過，平均 208.292 秒，觀察到 0 次工具／格式錯誤。
只有庫存第二問法成功；其餘三次在少量查詢後直接輸出錯誤小計，沒有完成必要的計價鏈。加入兩個範例在這四個案例中未優於 zero-shot；不能概括說 few-shot 一定更有效。

- **Qwen3-4B／plan_verify**：4/4 通過，平均 160.613 秒，觀察到 0 次工具／格式錯誤。
四個案例皆通過，兩種問法都產生正確數值並使用必要工具；庫存第二問法多一次庫存查詢，但仍完成任務。這是在本次六組中最穩定的設定，原始多模態示範沿用此提示；後續原生工具補測採獨立的工具協定與完成條件；四次通過不代表一般問題皆能成功。

每組只有兩個任務及其改寫，共四例，且 v2 介面曾參照先導失敗調整，因此是同任務的課堂比較，不是獨立測試集或一般模型排名。CPU、float32、8 執行緒固定；任務延遲包含模型的多步推論與工具，不含模型載入。大小模型的延遲差也反映重試／迴圈次數，不能直接解讀為單 token 速度。多模態完成條件屬後續功能補測，不回寫 24 次文字比較的成績。 文字比較使用自訂 ReAct JSON 協定，觀察到的是模型、提示及協定組合的表現，不能視為原生 tool calling 的最佳能力。

### 一次真實 ReAct 流程
問題：Quote 3 notebooks and 2 pens delivered to Hsinchu with STUDENT10. Look up both unit prices, calculate the merchandise subtotal, apply the discount, then get shipping. Final answer must include numeric subtotal, discounted_subtotal, shipping and total.

| 步驟 | 決策摘要 | Action | Observation |
|---|---|---|---|
|1|完成|lookup_product|{"sku": "notebook", "unit_price": 120, "currency": "TWD"}|
|2|完成|lookup_product|{"sku": "pen", "unit_price": 30, "currency": "TWD"}|
|3|完成|calculate_subtotal|{"subtotal": 420, "currency": "TWD", "items": [{"sku": "notebook", "quantity": 3}, {"sku": "pen", "quantity": 2}]}|
|4|完成|apply_discount|{"discounted_subtotal": 378.0, "discount": 42.0, "code": "STUDENT10"}|
|5|完成|quote_shipping|{"shipping": 80, "total": 458, "currency": "TWD"}|
|6|完成|final|{"subtotal": 420, "discounted_subtotal": 378, "shipping": 80, "total": 458}|

完整原始回傳：[trace](results/traces/Qwen3-4B_zero_shot_stationery_v1.json)

## 作業二：影像、快取與語音
首次多模態嘗試保留於 [multimodal_v2_attempt](results/multimodal_v2_attempt/manifest.json)。後續功能展示加入完成條件驗證：未實際執行必要工具或缺少產物時，將錯誤回饋交回模型繼續選擇操作；不替模型選擇下一步。明確提供 Skill 名稱的包裝格式可轉成標準動作，原始回傳與轉換均記錄。24 次文字比較保持原樣，未因補測覆寫。
實際 Agent trace：[八工具選單拼接](results/traces/image_eight_tools.json) · [線上下載再拼接](results/traces/image_acquisition.json) · [快取前](results/traces/cache_disabled.json) · [快取 miss](results/traces/cache_enabled_miss.json) · [語音對話](results/traces/voice_conversation.json)。
前八個工具：inspect_image、resize_image、crop_image、grayscale_image、edge_image、color_histogram、match_features、stitch_images。第九個 acquire_photo 下載 OpenCV 的真實 boat1／boat2 相片；第十與十一個為本機 Piper TTS、faster-whisper STT。與作業一的五個商店工具完全不同。

[影像工具回傳截圖](results/screenshots/image_functions.png) · [原始 JSON](results/image_function_calls.json)

![拼接結果預覽](results/previews/panorama.jpg)

方法：SIFT 特徵、0.72 ratio test、RANSAC homography、透視變換、distance feather blending。完整原圖為 3888×2592。實際兩圖配對 557，內點 425，內點比例 0.76302，重投影誤差中位數 0.3254 px，輸出 5442×3009；有黑色外框及可能的視差／接縫，不把它視為完美全景。

### 影像與語音函數用途

|Function|用途|
|---|---|
|inspect_image|讀取尺寸、平均亮度與 Laplacian 銳利度，作為處理前檢查。|
|resize_image|依指定寬度等比例縮放，降低後續處理成本。|
|crop_image|裁切指定矩形，分析局部區域。|
|grayscale_image|轉成單通道灰階，提供後續邊緣與結構分析輸入。|
|edge_image|執行 Canny 並回傳邊緣比例，用來觀察輪廓。|
|color_histogram|回傳各 BGR 通道正規化直方圖，描述整體色彩分布。|
|match_features|執行 SIFT、比例篩選與 RANSAC，估計兩圖對應及品質。|
|stitch_images|透視對齊及融合有重疊的照片，輸出全景圖。|
|acquire_photo|線上下載真實測試照片，記錄來源與雜湊後供處理。|
|text_to_speech|將 Agent 的英語回答轉成 WAV。|
|speech_to_text|把英語 WAV 辨識成文字，交給 Agent 或檢查語音回覆。|

### 相同問題的快取比較
未啟用快取：89.4077 秒；啟用後第一次 miss：86.4830 秒；5 次 hit 中位數：0.031514 秒；相對未快取加速 2837.1 倍。
所有 hit 答案一致：True；hit 不再呼叫模型：[0, 0, 0, 0, 0]。未快取與 miss 答案一致：True。
快取為完整 agent response 的精確比對快取，key 包含模型版本、提示方式、問題、工具定義、程式雜湊與輸入檔案內容；命中前確認輸出檔案內容仍一致。計時排除模型載入，miss 包含工具與 LLM；只有五次重複，不能用來估算一般服務吞吐量。

### 語音介面
本機英語 TTS／STT；測試輸入為合成語音，並非真人麥克風錄音。語音辨識文字交給同一個 Agent 選擇影像工具，再把結果轉成語音。支援 WAV 檔案對話；沒有宣稱已測試即時麥克風或中文辨識。
[語音測試資料](results/voice_demo.json) · [使用者指令 WAV](results/audio/user_command.wav) · [Agent 回覆 WAV](results/audio/agent_reply.wav)

實際辨識輸入：`Please inspect the image data slash boat1.jpg and tell me it's width and height.`

Agent 根據 inspect_image 的真實回傳回答：`The image data/boat1.jpg has a width of 3888 pixels and a height of 2592 pixels.`

回覆音訊再次辨識：`The image data slash boat1.jpg has a width of 3,888 pixels and a height of 2,592 pixels.`。數字讀音可能被辨識成分開的詞，原始音訊與完整 JSON 一併保留。

## 作業三：Skills 與自主產生程式碼
功能補測使用 [Qwen 原生 Hermes 工具呼叫格式](https://qwen.readthedocs.io/en/latest/framework/function_call.html)，透過 tokenizer 的 tools 參數傳入工具定義並以 tool 角色回傳觀察。兩個 Skill 在原生協定的名稱為 load_panorama_skill／load_image_quality_skill，對應原本兩份 SKILL.md；別名轉換完整記錄。原有自訂 JSON 協定的失敗保留於兩份多模態嘗試目錄。
[panorama-workflow](skills/panorama-workflow/SKILL.md) 說明拼接及品質檢查；[image-quality-audit](skills/image-quality-audit/SKILL.md) 指導量化影像分析，並明確指出現有工具缺少紅色分割及質心標記。
拼接 Skill 的實際 trace 依序讀取文件、呼叫 stitch_images 並根據 425 個內點等回傳數據回答；模型沒有依文件逐項呼叫獨立的 inspect_image／match_features。拼接工具內部仍執行特徵配對。這顯示讀取 Skill 有助於提供操作知識，但文件本身不保證每個建議步驟皆被遵守。[完整 trace](results/traces/skill_panorama.json)。
本作業使用開源本機 Qwen Agent 測試兩個 Skill。Skill 是按需讀取的文件，不是假裝成已執行的程式。進階 Agent 的每步 trace 都記錄完整 14 個候選：2 Skills、11 Functions、generate_code；final 為停止動作。
原生工具第一次生成的程式可執行、mask 像素數正確，但輸出為 Python repr、質心採 (row, column) 且未標記位置。模型收到格式錯誤後改呼叫 TTS，仍未修復；此嘗試完整保留於 [原始 Skill trace](results/traces/skill_codegen.json)。補充測試明確回饋這些錯誤，讓模型重新讀 Skill 並產生修正版；驗證同時檢查 JSON、(x, y) 及可見標記，沒有放寬成功條件。
91 第二輪原生補測產生縮排、sandbox 路徑及像素計數問題，使用者要求暫停時保留於 [暫停 trace](results/traces/skill_codegen_checked.json) 和 [當時產生的原始程式](generated/skill_codegen_checked-paused-step3/program.py)。161 的補測使用新的 run_id，沿用同一個模型 revision，明確回饋格式與語意錯誤，讓模型重新選擇工具並自行寫程式；沒有手改模型產物來通過驗證。
紅色區域任務使用已知幾何的合成影像。流程要求模型讀 Skill 後自行產生 Python，並在 bubblewrap 執行：無網路、輸入唯讀、輸出限定、CPU／記憶體／時間限制。生成程式、stdout、stderr、mask 與 overlay 均保留。驗證用的 ground truth 不暴露於生成程式的 /input。

161 首次補測仍將 0/255 mask 的值相加，錯報 2,040,000 像素；雖已修正 NumPy 數值無法 JSON 序列化的問題，籠統的面積／質心錯誤訊息未讓模型改正計數，12 輪後失敗。完整保留於 [161 首次失敗 trace](results/traces/skill_codegen_161_20261207T071642_208462Z.json)。下一輪只把驗證回饋拆成明確的像素計數及座標差異，告知模型應從實際 mask 計算非零像素並禁止硬編碼答案；成功條件維持不變。這是具測試回饋的功能修復展示，不能視為無提示的一次成功率。

|步驟|可選數|選擇|觀察摘要|
|---|---:|---|---|
|1|14|skill:image-quality-audit|{"skill": "image-quality-audit"}|
|2|14|inspect_image|{"path": "data/color_scene.png", "width": 320, "height": 240, "brightness": 191.695, "sharpness": 487.294, "sha256": "1786fba4dd4479a9adab2b380bcc9835abfe9d15dc1343bccf5425462b9dc402"}|
|3|14|generate_code|{"returncode": 1, "stdout": "", "stderr": "Traceback (most recent call last):\n  File \"/output/program.py\", line 48, in <module>\n    print(json.dumps({\n  File \"/usr/lib/python3.10/json/__init__.py\", line 231, in dumps\n    return _default_encoder.encode(obj)\n  File \"/usr/lib/python3.10/json/encoder.py\", line 199, in encode\n    chunks = self.iterencode(o, _one_shot=True)\n  File \"/usr/lib/python3.10/json/encoder.py\", line 257, in iterencode\n    return _iterencode(o, 0)\n  File \"/usr/lib/python3.10/json/encoder.py\", line 179, in default\n    raise TypeError(f'Object of type {o.__class__.__name__} '\nTypeError: Object of type uint64 is not JSON serializable\n", "program": "genera|
|4|14|generate_code|{"returncode": 0, "stdout": "{\"red_pixels\": 2040000, \"centroid\": [89.5, 99.5]}\n", "stderr": "", "program": "generated/skill_codegen_161_20261207T072332_739083Z-step4/program.py", "files": ["generated/skill_codegen_161_20261207T072332_739083Z-step4/mask.png", "generated/skill_codegen_161_20261207T072332_739083Z-step4/overlay.png"], "sandbox": "bubblewrap; network disabled; input read-only; isolated output; CPU/memory/time limits"}|
|5|14|final|{"error": "Completion not verified: Pixel count mismatch: your JSON reports 2040000 but the saved mask contains 8000 nonzero pixels. A binary uint8 mask has values 0 and 255, so summing its values overcounts by 255. Repair the program to count nonzero mask pixels dynamically, cast to Python int, and execute again; do not hardcode the measured count."}|
|6|14|generate_code|{"returncode": 0, "stdout": "{\"red_pixels\": 8000, \"centroid\": [89.5, 99.5]}\n", "stderr": "", "program": "generated/skill_codegen_161_20261207T072332_739083Z-step6/program.py", "files": ["generated/skill_codegen_161_20261207T072332_739083Z-step6/mask.png", "generated/skill_codegen_161_20261207T072332_739083Z-step6/overlay.png"], "sandbox": "bubblewrap; network disabled; input read-only; isolated output; CPU/memory/time limits"}|
|7|14|final|{}|

[完整決策與生成程式 trace](results/traces/skill_codegen_161_20261207T072332_739083Z.json)

實際生成的 mask：IoU 1.0000，紅色像素 8000，質心 [89.5, 99.5]。程式必須在先前一輪觀察到 Skill 文件後才生成；此項獨立檢查為 True。

[模型產生的 Python](generated/skill_codegen_161_20261207T072332_739083Z-step6/program.py) · [binary mask](generated/skill_codegen_161_20261207T072332_739083Z-step6/mask.png) · [質心 overlay](generated/skill_codegen_161_20261207T072332_739083Z-step6/overlay.png)

![實際質心標記](generated/skill_codegen_161_20261207T072332_739083Z-step6/overlay.png)

[六組比較截圖](results/screenshots/model_comparison.png) · [快取比較截圖](results/screenshots/cache_evidence.png) · [語音流程截圖](results/screenshots/voice_evidence.png) · [Skill 實際執行截圖](results/screenshots/skill_evidence.png)

## 重現與驗證
搬移檔案逐一核對雜湊，24 次原始比較的兩份 scores 與 24 份 trace 另以 SHA-256 凍結。161 的 sandbox 路徑與 Python runtime 掛載已通過獨立 CPU 檢查；GPU 啟動前二次確認沒有運算程序或未知繪圖程序，只允許已核對 GPU UUID、PID、啟動時間、UID 與執行檔的 GDM 系統登入畫面。持續監控若遇其他程序就只停止自己的工作。補測結束先釋放 GPU，再用 CPU 驗證及渲染報告。
[搬移紀錄](results/migration_161.json) · [161 環境檢查](results/environment_161_checks.json) · [161 執行環境](results/runtime_161.json) · [161 GPU 監控](results/gpu_guard_161.jsonl)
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
