"""Build HTML evidence, real browser screenshots and a Traditional Chinese report."""
import sys,json,html,statistics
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
# Small JPEG previews are committed; full-resolution PNGs remain reproducible on host 91.
preview_dir=ROOT/"results/previews";preview_dir.mkdir(exist_ok=True)
for name in ["panorama","boat_gray","boat_edges"]:
 source=ROOT/"results/images"/(name+".png")
 if source.exists():
  im=cv2.imread(str(source));scale=min(1,1400/im.shape[1]);im=cv2.resize(im,(round(im.shape[1]*scale),round(im.shape[0]*scale)))
  cv2.imwrite(str(preview_dir/(name+".jpg")),im,[cv2.IMWRITE_JPEG_QUALITY,88])
rows=read("results/Qwen2.5-3B-Instruct_scores.json",[])+read("results/Qwen3-4B_scores.json",[])
report=["# Week 9：Function Calling、ReAct、Skills 與動態程式生成",""]
complete=read("results/verification.json",{}).get("passed",False)
report+=["狀態："+("程式與實驗已完成並通過結果驗證。" if complete else "**實作及 CPU 檢查完成；模型實驗執行中（裝置與精度以 runtime／trace 記錄為準），尚未宣稱整份作業完成。**"),"",
"課程 PDF 第 98–100 頁為三份作業依據；原資料夾只有兩張作業截圖，第三份已從 PDF 核對。所有實作、模型下載、推論、影像與語音處理、報告渲染均在主機 91 進行。",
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
aggregates=[]
for model in ["Qwen/Qwen2.5-3B-Instruct","Qwen/Qwen3-4B"]:
 for prompt in ["zero_shot","few_shot","plan_verify"]:
  rr=[r for r in rows if r["model"]==model and r["style"]==prompt]
  if rr:
   item={"model":model.split("/")[-1],"prompt":prompt,"runs":len(rr),"successes":sum(x["passed"] for x in rr),"mean_seconds":round(statistics.mean(x["seconds"] for x in rr),3),"tool_errors":sum(x["errors"] for x in rr)}
   aggregates.append(item)
   report.append("|"+item["model"]+"|"+prompt+"|"+str(item["successes"])+"/"+str(len(rr))+"|"+str(item["mean_seconds"])+"|"+str(item["tool_errors"])+"|")
  else:report.append("|"+model.split("/")[-1]+"|"+prompt+"|待執行|—|—|")
if rows:
 report+=["","成功需同時滿足四個數值欄位與必要工具覆蓋；失敗案例保留，不重寫成成功。只有每格四個案例，結果是這份小型課堂測試，不能推論一般模型排名。"]
 for a in aggregates:
  report+=["",f'- **{a["model"]}／{a["prompt"]}**：{a["successes"]}/{a["runs"]} 通過，平均 {a["mean_seconds"]} 秒，觀察到 {a["tool_errors"]} 次工具／格式錯誤。']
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
"前八個工具：inspect_image、resize_image、crop_image、grayscale_image、edge_image、color_histogram、match_features、stitch_images。第九個 acquire_photo 下載 OpenCV 的真實 boat1／boat2 相片；第十與十一個為本機 Piper TTS、faster-whisper STT。與作業一的五個商店工具完全不同。",
"",
"[影像工具回傳截圖](results/screenshots/image_functions.png) · [原始 JSON](results/image_function_calls.json)",
"",
"![拼接結果預覽](results/previews/panorama.jpg)",
"",
"方法：SIFT 特徵、0.72 ratio test、RANSAC homography、透視變換、distance feather blending。完整原圖為 3888×2592。實際兩圖配對 557，內點 425，內點比例 0.76302，重投影誤差中位數 0.3254 px，輸出 5442×3009；有黑色外框及可能的視差／接縫，不把它視為完美全景。"]
cache=read("results/cache_benchmark.json")
if cache:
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
cg=read("results/traces/skill_codegen.json");st=read("results/traces/skill_panorama.json")
report+=["","## 作業三：Skills 與自主產生程式碼",
"[panorama-workflow](skills/panorama-workflow/SKILL.md) 說明拼接及品質檢查；[image-quality-audit](skills/image-quality-audit/SKILL.md) 指導量化影像分析，並明確指出現有工具缺少紅色分割及質心標記。",
"本作業使用開源本機 Qwen Agent 測試兩個 Skill。Skill 是按需讀取的文件，不是假裝成已執行的程式。進階 Agent 的每步 trace 都記錄完整 14 個候選：2 Skills、11 Functions、generate_code；final 為停止動作。",
"紅色區域任務使用已知幾何的合成影像。模型讀 Skill 後自行產生 Python，實際在 bubblewrap 執行：無網路、輸入唯讀、輸出限定、CPU／記憶體／時間限制。生成程式、stdout、stderr、mask 與 overlay 均保留。驗證用的 ground truth 不暴露於生成程式的 /input。"]
if cg:
 report+=["","|步驟|可選數|選擇|觀察摘要|","|---|---:|---|---|"]
 for s in cg["steps"]:
  d=s.get("decision",{});o=s.get("observation",{})
  summary={k:v for k,v in o.items() if k not in ["content"]}
  report.append(f'|{s["step"]}|{len(s["available_actions"])}|{d.get("action")}|'+json.dumps(summary,ensure_ascii=False).replace("|","/")[:700]+"|")
 report+=["","[完整決策與生成程式 trace](results/traces/skill_codegen.json)"]
page("skill_evidence","作業三｜Skills、Functions 與程式生成",'<section><pre>'+pretty({"panorama_actions":[s.get("decision",{}) for s in st["steps"]] if st else "pending","codegen_trace":cg or "pending"})+'</pre></section>')
report+=["","## 重現與驗證",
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
print("Report and",len(pages),"browser screenshots generated on 91",flush=True)
