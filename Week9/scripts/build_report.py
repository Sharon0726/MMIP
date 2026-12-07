"""Build HTML evidence, real browser screenshots and a Traditional Chinese report."""
import sys,json,html,statistics,socket
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from common import ROOT,dump,digest
import cv2
def read(path,default=None):
 p=ROOT/path
 return json.loads(p.read_text()) if p.exists() else default
def pretty(x):return html.escape(json.dumps(x,ensure_ascii=False,indent=2))
style="""body{font:17px/1.65 'Noto Sans CJK TC','Noto Sans',sans-serif;margin:42px;color:#193047;background:#f5f7fa}h1,h2{color:#073d66}main{max-width:1120px;margin:auto}section{background:white;padding:25px 32px;margin:22px 0;border:1px solid #d9e1e8;border-radius:10px}pre{font:14px/1.5 'DejaVu Sans Mono',monospace;white-space:pre-wrap;overflow-wrap:anywhere;background:#eef3f8;padding:18px}img{max-width:100%;height:auto}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccc;padding:9px;text-align:left}.tag{color:#725200;background:#fff5cd;padding:8px}a{color:#005b97}"""
screens=ROOT/"results/screenshots";screens.mkdir(exist_ok=True)
from playwright.sync_api import sync_playwright
pages=[]
def page(name,title,body):
 file=ROOT/"results"/(name+".html")
 file.write_text('<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><style>'+style+'</style><main><h1>'+html.escape(title)+'</h1>'+body+'</main></html>',encoding="utf-8")
 pages.append((name,file))
text=read("results/text_function_calls.json",[])
page("text_functions","作業一｜五個 Function 的實際回傳",''.join('<section><h2>'+html.escape(x["function"])+'</h2><pre>'+pretty({"arguments":x["arguments"],"returned":x["returned"]})+'</pre></section>' for x in text))
images=read("results/image_function_calls.json",[])
selected=[x for x in images if x["function"] in ["inspect_image","grayscale_image","edge_image","match_features","stitch_images","acquire_photo"]]
page("image_functions","作業二｜影像工具與線上照片取得",''.join('<section><h2>'+x["function"]+'</h2><pre>'+pretty(x)+'</pre></section>' for x in selected))
# Small JPEG previews are committed; full-resolution PNGs remain in the migrated remote workspace.
preview_dir=ROOT/"results/previews";preview_dir.mkdir(exist_ok=True)
for name in ["panorama","boat_gray","boat_edges"]:
 source=ROOT/"results/images"/(name+".png")
 if source.exists():
  im=cv2.imread(str(source));scale=min(1,1400/im.shape[1]);im=cv2.resize(im,(round(im.shape[1]*scale),round(im.shape[0]*scale)))
  cv2.imwrite(str(preview_dir/(name+".jpg")),im,[cv2.IMWRITE_JPEG_QUALITY,88])
rows=read("results/Qwen2.5-3B-Instruct_scores.json",[])+read("results/Qwen3-4B_scores.json",[])
report=["# Week 9：Function Calling、ReAct、Skills 與動態程式生成",""]
complete=read("results/verification.json",{}).get("passed",False)
report+=["狀態："+("程式與實驗已完成並通過結果驗證。" if complete else "**尚未通過全部結果檢查；待修正項目以 verification.json 為準，尚未宣稱整份作業完成。**"),"",
"課程 PDF 第 98–100 頁為三份作業依據；原資料夾只有兩張作業截圖，第三份已從 PDF 核對。初始實作、24 次文字比較及影像／語音／快取實驗在主機 91 進行；依使用者指示搬移後，最後的 Skill 程式生成補測與報告渲染在 161 的一般帳號 shinyi 執行。本機僅負責傳輸、檢視與 GitHub 上傳。",
"",
"24 次正式比較與主要影像／快取／語音展示使用 91 的 CPU、float32、8 執行緒、0 張 GPU。最後一項 Skill 生成程式補測改到 161 的 RTX 4060 Ti 16GB、float16，與原先比較分開記錄。91 的 CUDA 故障紀錄仍保留；CPU 延遲不代表 GPU 推論速度。",
"",
"## 作業一：五個 Function 與六組比較",
"先導測試保留於 [pilot_v1](results/pilot_v1/manifest.json)：前五次完成測試皆未通過，第六次中斷。觀察到捏造 SKU 與照抄不在工具選單內的範例工具。正式比較統一加入 SKU／城市／折扣碼 enum、購物籃結構及簡明錯誤回饋，few-shot 改為兩個真實工具範例；這是以先導資料改良介面後的同一組任務比較，不是獨立測試集的泛化估計。",
"情境為虛構文具／電腦周邊商店，價格不是即時商品報價。五個工具為查價格、查庫存、算小計、折扣、運費。任務 A：3 本筆記本＋2 支筆，STUDENT10，寄新竹，標準答案 458 TWD。任務 B：請求 3 SSD＋4 鍵盤，僅買有庫存數量（3＋2），STUDENT10，寄台北，標準答案 3510 TWD。",
"",
"[五個函數的實際回傳截圖](results/screenshots/text_functions.png) · [原始 JSON](results/text_function_calls.json)",
"",
"兩個模型：Qwen2.5-3B-Instruct、Qwen3-4B（關閉 thinking）。三種提示：zero-shot ReAct、few-shot ReAct、plan-and-verify ReAct。每格含 2 任務 × 2 問法，總計 24 次；greedy decoding，模型選擇每一步工具，回傳觀察後再決策。記錄簡短決策理由、Action、Observation，不把內部思考鏈當作證據。",
"",
"| 模型 | 提示 | 成功／4 | 平均秒數 | 工具錯誤數 |","|---|---|---:|---:|---:|"]
# Explain the actual interfaces next to the measured evidence.
text_purposes={"lookup_product":"查詢指定 SKU 的單價與幣別，供訂單核價。","check_inventory":"回傳庫存與可購數量，處理缺貨而不超賣。","calculate_subtotal":"按商品與數量計算折扣前小計。","apply_discount":"檢查折扣碼並計算折扣金額及折後小計。","quote_shipping":"依城市與折後金額計算運費及含運總額。"}
# Insert explanations before the model comparison table.
start=report.index("| 模型 | 提示 | 成功／4 | 平均秒數 | 工具錯誤數 |")
explanations=["### 五個函數的用途","","|Function|用途|本次實際回傳重點|","|---|---|---|"]
for call in text:
 explanations.append("|`"+call["function"]+"`|"+text_purposes[call["function"]]+"|`"+json.dumps(call["returned"],ensure_ascii=False)+"`|")
explanations += ["","任務 A 使用查單價、小計、折扣、運費四個工具；任務 B 使用庫存、小計、折扣、運費四個工具，兩任務合計涵蓋五個函數。","","### 兩種提問方式","","以下原文取自正式 trace，各問法均參與六組比較：",""]
seen_questions=set()
for row in rows:
 key=(row["task"],row["variant"])
 if key in seen_questions:continue
 seen_questions.add(key)
 qt=read("results/traces/"+row["run_id"]+".json")
 explanations += [f'- **{row["task"]}／問法 {row["variant"]}**：'+qt["question"]]
explanations += ["","### 六組實測結果",""]
report[start:start]=explanations
aggregates=[]
for model in ["Qwen/Qwen2.5-3B-Instruct","Qwen/Qwen3-4B"]:
 for prompt in ["zero_shot","few_shot","plan_verify"]:
  rr=[r for r in rows if r["model"]==model and r["style"]==prompt]
  if rr:
   item={"model":model.split("/")[-1],"prompt":prompt,"runs":len(rr),"successes":sum(x["passed"] for x in rr),"mean_seconds":round(statistics.mean(x["seconds"] for x in rr),3),"tool_errors":sum(x["errors"] for x in rr)}
   aggregates.append(item)
   report.append("|"+item["model"]+"|"+prompt+"|"+str(item["successes"])+"/"+str(len(rr))+"|"+str(item["mean_seconds"])+"|"+str(item["tool_errors"])+"|")
  else:report.append("|"+model.split("/")[-1]+"|"+prompt+"|待執行|—|—|")
analysis=read("results/text_analysis.json",{})
if rows:
 report+=["","成功需同時滿足四個數值欄位與必要工具覆蓋；失敗案例保留，不重寫成成功。只有每格四個案例，結果是這份小型課堂測試，不能推論一般模型排名。"]
 for a in aggregates:
  report+=["",f'- **{a["model"]}／{a["prompt"]}**：{a["successes"]}/{a["runs"]} 通過，平均 {a["mean_seconds"]} 秒，觀察到 {a["tool_errors"]} 次工具／格式錯誤。']
  report.append(analysis.get(a["model"]+"/"+a["prompt"],""))
 report+=["",analysis.get("limitations","")]
 successful=next((r for r in rows if r["passed"]),rows[0])
 t=read("results/traces/"+successful["run_id"]+".json")
 report+=["","### 一次真實 ReAct 流程","問題："+t["question"],"","| 步驟 | 決策摘要 | Action | Observation |","|---|---|---|---|"]
 for s in t["steps"]:
  d=s.get("decision",{})
  observation=json.dumps(s.get("observation",d.get("answer")),ensure_ascii=False)
  report.append("|"+str(s["step"])+"|"+str(d.get("reason","完成")).replace("|","/")+"|"+str(d.get("action","parse error"))+"|"+observation.replace("|","/")+"|")
 report+=["","完整原始回傳："+f'[trace](results/traces/{successful["run_id"]}.json)']
page("model_comparison","作業一｜兩個模型 × 三種提示",'<section><pre>'+pretty(aggregates or {"status":"GPU experiments pending"})+'</pre></section>')
report+=["","## 作業二：影像、快取與語音",
"首次多模態嘗試保留於 [multimodal_v2_attempt](results/multimodal_v2_attempt/manifest.json)。後續功能展示加入完成條件驗證：未實際執行必要工具或缺少產物時，將錯誤回饋交回模型繼續選擇操作；不替模型選擇下一步。明確提供 Skill 名稱的包裝格式可轉成標準動作，原始回傳與轉換均記錄。24 次文字比較保持原樣，未因補測覆寫。",
"實際 Agent trace：[八工具選單拼接](results/traces/image_eight_tools.json) · [線上下載再拼接](results/traces/image_acquisition.json) · [快取前](results/traces/cache_disabled.json) · [快取 miss](results/traces/cache_enabled_miss.json) · [語音對話](results/traces/voice_conversation.json)。",
"前八個工具：inspect_image、resize_image、crop_image、grayscale_image、edge_image、color_histogram、match_features、stitch_images。第九個 acquire_photo 下載 OpenCV 的真實 boat1／boat2 相片；第十與十一個為本機 Piper TTS、faster-whisper STT。與作業一的五個商店工具完全不同。",
"",
"[影像工具回傳截圖](results/screenshots/image_functions.png) · [原始 JSON](results/image_function_calls.json)",
"",
"![拼接結果預覽](results/previews/panorama.jpg)",
"",
"方法：SIFT 特徵、0.72 ratio test、RANSAC homography、透視變換、distance feather blending。完整原圖為 3888×2592。實際兩圖配對 557，內點 425，內點比例 0.76302，重投影誤差中位數 0.3254 px，輸出 5442×3009；有黑色外框及可能的視差／接縫，不把它視為完美全景。"]
report += ["","### 影像與語音函數用途","","|Function|用途|","|---|---|",
"|inspect_image|讀取尺寸、平均亮度與 Laplacian 銳利度，作為處理前檢查。|",
"|resize_image|依指定寬度等比例縮放，降低後續處理成本。|",
"|crop_image|裁切指定矩形，分析局部區域。|",
"|grayscale_image|轉成單通道灰階，提供後續邊緣與結構分析輸入。|",
"|edge_image|執行 Canny 並回傳邊緣比例，用來觀察輪廓。|",
"|color_histogram|回傳各 BGR 通道正規化直方圖，描述整體色彩分布。|",
"|match_features|執行 SIFT、比例篩選與 RANSAC，估計兩圖對應及品質。|",
"|stitch_images|透視對齊及融合有重疊的照片，輸出全景圖。|",
"|acquire_photo|線上下載真實測試照片，記錄來源與雜湊後供處理。|",
"|text_to_speech|將 Agent 的英語回答轉成 WAV。|",
"|speech_to_text|把英語 WAV 辨識成文字，交給 Agent 或檢查語音回覆。|"]
cache=read("results/cache_benchmark.json")
if cache and all(cache.get("hit_flags",[])):
 report+=["","### 相同問題的快取比較",
 f'未啟用快取：{cache["disabled_seconds"]:.4f} 秒；啟用後第一次 miss：{cache["enabled_miss_seconds"]:.4f} 秒；5 次 hit 中位數：{statistics.median(cache["hit_seconds"]):.6f} 秒；相對未快取加速 {cache["speedup_vs_disabled"]:.1f} 倍。',
 f'所有 hit 答案一致：{cache["same_answer_all_hits"]}；hit 不再呼叫模型：{cache["hit_llm_calls"]}。未快取與 miss 答案一致：{cache["disabled_vs_miss_same_answer"]}。',
 "快取為完整 agent response 的精確比對快取，key 包含模型版本、提示方式、問題、工具定義、程式雜湊與輸入檔案內容；命中前確認輸出檔案內容仍一致。計時排除模型載入，miss 包含工具與 LLM；只有五次重複，不能用來估算一般服務吞吐量。"]
page("cache_evidence","作業二｜快取前後實測",'<section><pre>'+pretty(cache or {"status":"pending"})+'</pre></section>')
voice=read("results/voice_demo.json",read("results/cpu_checks.json",{}).get("speech_roundtrip",{}))
report+=["","### 語音介面",
"本機英語 TTS／STT；測試輸入為合成語音，並非真人麥克風錄音。語音辨識文字交給同一個 Agent 選擇影像工具，再把結果轉成語音。支援 WAV 檔案對話；沒有宣稱已測試即時麥克風或中文辨識。",
("[語音測試資料](results/voice_demo.json) · [使用者指令 WAV](results/audio/user_command.wav) · [Agent 回覆 WAV](results/audio/agent_reply.wav)" if (ROOT/"results/voice_demo.json").exists() else "完整 Agent 語音對話待模型實驗；目前 CPU smoke test 已通過，見 [CPU 檢查](results/cpu_checks.json) 與 [測試語音](results/audio/smoke_command.wav)。")]
page("voice_evidence","作業二｜語音輸入與回覆",'<section><pre>'+pretty(voice)+'</pre></section>')
if voice.get("completion_verified"):
 report += ["", "實際辨識輸入：`"+voice["stt"]["text"]+"`", "", "Agent 根據 inspect_image 的真實回傳回答：`"+str(voice["agent_answer"])+"`", "", "回覆音訊再次辨識：`"+voice["response_stt"]["text"]+"`。數字讀音可能被辨識成分開的詞，原始音訊與完整 JSON 一併保留。"]
selection=read("results/skill_codegen_selection.json",{"trace":"skill_codegen"})
cg_name=selection["trace"]
cg=read("results/traces/"+cg_name+".json");st=read("results/traces/skill_panorama.json")
report+=["","## 作業三：Skills 與自主產生程式碼",
"功能補測使用 [Qwen 原生 Hermes 工具呼叫格式](https://qwen.readthedocs.io/en/latest/framework/function_call.html)，透過 tokenizer 的 tools 參數傳入工具定義並以 tool 角色回傳觀察。兩個 Skill 在原生協定的名稱為 load_panorama_skill／load_image_quality_skill，對應原本兩份 SKILL.md；別名轉換完整記錄。原有自訂 JSON 協定的失敗保留於兩份多模態嘗試目錄。",
"[panorama-workflow](skills/panorama-workflow/SKILL.md) 說明拼接及品質檢查；[image-quality-audit](skills/image-quality-audit/SKILL.md) 指導量化影像分析，並明確指出現有工具缺少紅色分割及質心標記。",
"拼接 Skill 的實際 trace 依序讀取文件、呼叫 stitch_images 並根據 425 個內點等回傳數據回答；模型沒有依文件逐項呼叫獨立的 inspect_image／match_features。拼接工具內部仍執行特徵配對。這顯示讀取 Skill 有助於提供操作知識，但文件本身不保證每個建議步驟皆被遵守。[完整 trace](results/traces/skill_panorama.json)。",
"本作業使用開源本機 Qwen Agent 測試兩個 Skill。Skill 是按需讀取的文件，不是假裝成已執行的程式。進階 Agent 的每步 trace 都記錄完整 14 個候選：2 Skills、11 Functions、generate_code；final 為停止動作。",
"原生工具第一次生成的程式可執行、mask 像素數正確，但輸出為 Python repr、質心採 (row, column) 且未標記位置。模型收到格式錯誤後改呼叫 TTS，仍未修復；此嘗試完整保留於 [原始 Skill trace](results/traces/skill_codegen.json)。補充測試明確回饋這些錯誤，讓模型重新讀 Skill 並產生修正版；驗證同時檢查 JSON、(x, y) 及可見標記，沒有放寬成功條件。",
"91 第二輪原生補測產生縮排、sandbox 路徑及像素計數問題，使用者要求暫停時保留於 [暫停 trace](results/traces/skill_codegen_checked.json) 和 [當時產生的原始程式](generated/skill_codegen_checked-paused-step3/program.py)。161 的補測使用新的 run_id，沿用同一個模型 revision，明確回饋格式與語意錯誤，讓模型重新選擇工具並自行寫程式；沒有手改模型產物來通過驗證。",
"紅色區域任務使用已知幾何的合成影像。流程要求模型讀 Skill 後自行產生 Python，並在 bubblewrap 執行：無網路、輸入唯讀、輸出限定、CPU／記憶體／時間限制。生成程式、stdout、stderr、mask 與 overlay 均保留。驗證用的 ground truth 不暴露於生成程式的 /input。"]
report += ["","161 首次補測仍將 0/255 mask 的值相加，錯報 2,040,000 像素；雖已修正 NumPy 數值無法 JSON 序列化的問題，籠統的面積／質心錯誤訊息未讓模型改正計數，12 輪後失敗。完整保留於 [161 首次失敗 trace](results/traces/skill_codegen_161_20261207T071642_208462Z.json)。下一輪只把驗證回饋拆成明確的像素計數及座標差異，告知模型應從實際 mask 計算非零像素並禁止硬編碼答案；成功條件維持不變。這是具測試回饋的功能修復展示，不能視為無提示的一次成功率。"]
if cg:
 report+=["","|步驟|可選數|選擇|觀察摘要|","|---|---:|---|---|"]
 for s in cg["steps"]:
  d=s.get("decision",{});o=s.get("observation",{})
  summary={k:v for k,v in o.items() if k not in ["content"]}
  report.append(f'|{s["step"]}|{len(s["available_actions"])}|{d.get("action")}|'+json.dumps(summary,ensure_ascii=False).replace("|","/")[:700]+"|")
 report+=["",f"[完整決策與生成程式 trace](results/traces/{cg_name}.json)"]
verification=read("results/verification.json",{})
generated=verification.get("details",{}).get("generated_mask",{})
def compact_steps(t):
 return [{"step":s["step"],"model_turn":s.get("model_turn"),"choices":len(s["available_actions"]),"action":s.get("decision",{}).get("action"),"observation":{k:v for k,v in s.get("observation",{}).items() if k not in ["content"]}} for s in (t or {}).get("steps",[])]
skill_html='<section><h2>兩個 Skill 的實際決策</h2><pre>'+pretty({"panorama":compact_steps(st),"image_quality":compact_steps(cg)})+'</pre></section>'
if generated:
 folder=generated["folder"]
 report += ["",f'實際生成的 mask：IoU {generated["iou"]:.4f}，紅色像素 {generated["red_pixels"]}，質心 {generated["centroid"]}。程式必須在先前一輪觀察到 Skill 文件後才生成；此項獨立檢查為 {verification["checks"].get("skill_observed_in_prior_model_turn",False)}。',"",f'[模型產生的 Python]({folder}/program.py) · [binary mask]({folder}/mask.png) · [質心 overlay]({folder}/overlay.png)',"",f'![實際質心標記]({folder}/overlay.png)']
 skill_html+='<section><h2>生成程式的實際產物</h2><pre>'+pretty(generated)+'</pre><img src="../'+folder+'/mask.png"><img src="../'+folder+'/overlay.png"></section>'
page("skill_evidence","作業三｜Skills、Functions 與程式生成",skill_html)
report += ["","[六組比較截圖](results/screenshots/model_comparison.png) · [快取比較截圖](results/screenshots/cache_evidence.png) · [語音流程截圖](results/screenshots/voice_evidence.png) · [Skill 實際執行截圖](results/screenshots/skill_evidence.png)"]
report+=["","## 重現與驗證",
"搬移檔案逐一核對雜湊，24 次原始比較的兩份 scores 與 24 份 trace 另以 SHA-256 凍結。161 的 sandbox 路徑與 Python runtime 掛載已通過獨立 CPU 檢查；GPU 啟動前二次確認沒有運算程序或未知繪圖程序，只允許已核對 GPU UUID、PID、啟動時間、UID 與執行檔的 GDM 系統登入畫面。持續監控若遇其他程序就只停止自己的工作。補測結束先釋放 GPU，再用 CPU 驗證及渲染報告。",
"[搬移紀錄](results/migration_161.json) · [161 環境檢查](results/environment_161_checks.json) · [161 執行環境](results/runtime_161.json) · [161 GPU 監控](results/gpu_guard_161.jsonl)",
"見 [README](README.md)。[結果驗證](results/verification.json)、[CPU 檢查](results/cpu_checks.json)、[GPU 使用紀錄](results/gpu_guard.jsonl)、[模型 commit](results/model_revisions.json)。",
"",
"## 期末構想表單",
"使用者於 2026-12-06 表示已手動完成期末構想表單，並要求跳過。此項不再列為本任務未完成事項。[先前準備的參考構想](FINAL_PROJECT_IDEA.md) 不代表實際填表內容。",
"",
"## 參考與資料來源",
"- [ReAct 論文](https://arxiv.org/abs/2210.03629)",
"- [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct)",
"- [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B)",
"- [OpenCV 測試影像](https://github.com/opencv/opencv_extra/tree/4.x/testdata/stitching)；工具回傳保留來源 URL 與 SHA-256。",
"- [Piper voice](https://huggingface.co/rhasspy/piper-voices/tree/main/en/en_US/lessac/medium)",
"- [faster-whisper](https://github.com/SYSTRAN/faster-whisper)"
]
(ROOT/"REPORT.md").write_text("\n".join(report)+"\n",encoding="utf-8")
with sync_playwright() as p:
 browser=p.chromium.launch(headless=True,args=["--no-sandbox"])
 tab=browser.new_page(viewport={"width":1280,"height":1000},device_scale_factor=1)
 for name,file in pages:
  tab.goto(file.as_uri());tab.screenshot(path=str(screens/(name+".png")),full_page=True)
 browser.close()
print("Report and",len(pages),"browser screenshots generated on",socket.gethostname(),flush=True)
