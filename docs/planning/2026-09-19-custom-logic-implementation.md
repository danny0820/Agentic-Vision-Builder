# 自訂節點與即時流程實作

以 2026-09-18 roadmap 與 2026-09-19 使用者補充為準：使用者在畫布加入內建與自由撰寫／Agent 生成節點，自行拉線完成計數、分類；不提供應用模板作為替代。

## 共用介面

流程入口改為同一列 Train／Inference／Application。既有 Train／Inference 契約保持相容；Application 使用可版本化的擴充推論契約，從空白畫布加入與連接節點，切換模式保留其未存草稿。Real-time 載入保存的 Application 版本。

- 自訂定義：`{id, version, name, description, code, code_hash, params_schema, output_schema, initial_state, tests, origin}`。建立 POST `/api/custom-nodes`，更新 POST `/api/custom-nodes/{id}/versions`，查詢 GET `/api/custom-nodes`、GET `/api/custom-nodes/{id}/versions/{version}`。測試 POST `/api/custom-nodes/test`，body `{definition, payloads, params}`；回覆 `{passed, results, error, elapsed_ms}`。GET `/api/custom-nodes/runner` 回覆 `{ready, backend, detail}`。
- `run(payload, state, params)` 回傳 `{outputs: object, state: object, events: object[], metrics: object}`。純 JSON；框是原圖 xyxy。payload `{frame:{session_id,run_epoch,frame_id,timestamp,width,height,source},objects:[],events:[],outputs:{},metrics:{}}`。物件 `{object_id,track_id?,observed,bbox,confidence,label,classification?}`；classification 為 `{label,confidence,classes:[{name,confidence}]}`。outputs 和 metrics 以節點 id 命名。line 參數為 `{x1,y1,x2,y2}` 正規化座標，executor 轉像素後提供給程式。
- Worker：`CustomRunner()` context manager；`run(definition: dict,payload: dict,state: dict,params: dict)->dict`；`close()`；`runner_status()->dict`。definition code/hash/schema 必須驗證。長駐隔離程序，環境不能建立隔離時明确拒絕執行，不在 host eval。測試可 mock 隔離邊界，但實際 runner 測試必須標明環境限制。
- 流程：`{id,project_id,name,version,nodes:[{id,position:{x,y},data:{kind,label?,artifact_id?,definition_id?,definition_version?,params:{}}}],edges:[{id,source,target}]}`。kind：input, detector, tracker, object_crop, preprocess, classifier, custom_logic, result。線性連線、允許多個 custom_logic 實例。各模型 artifact_id 分開綁定；分類器讀 crop 集合。
- 流程保存 POST `/api/projects/{pid}/pipelines` body `{name,nodes,edges}`；每次建立不可變版本。GET 同路徑列表，GET `/api/projects/{pid}/pipelines/{id}` 詳情。preview POST 同詳情路徑 `/preview` body `{image_id}`，執行同一 executor 回傳 payload。
- 即時 GET `/api/realtime/sessions`、POST `/api/projects/{pid}/realtime` body `{pipeline_id,source:{kind:'camera',index:0}}` 或 `{kind:'video',video_id}`；GET `/api/realtime/sessions/{id}` 回傳 `{id,project_id,pipeline_id,status,error,run_epoch,frame_id,processed_frames,dropped_frames,elapsed_ms,last_result,last_frame_at,preview_url}`；POST 同路徑 `/stop`；GET 同路徑 `/frame?frame_id=...` 只傳匹配 frame_id 的 JPEG。影片 POST `/api/projects/{pid}/realtime/videos` multipart file，回傳 `{id,name}`。只允許一個 active session，與既有訓練／檢測互斥。歷史結果 bounded，錯誤保留 last_result 但明示 stale。
- Agent POST `/api/projects/{pid}/custom-node-agent` body `{prompt,current_flow?,upstream_sample?,definition?,required_checks?}`；required_checks 選填 crossing/count/classification。回傳程式 definitions、explanation、tests、diagnostics、prerequisites、guidance_version、passed、provider、model。生成真實 code、schema、state、tests；先做介面預檢，再用共用 runner 與獨立行為案例驗證，最多修正兩次。UI 展示程式／測試並選擇加入畫布，不套應用模板。

## 工作分工與驗證

1. 自訂定義／隔離 runner／API／測試（獨立新 backend 模組）。
2. 推論流程契約／追蹤／逐件裁切分類／保存／preview／相機與影片 session（獨立新 backend 模組）。
3. 前端自訂節點編輯器、可自由拉線畫布、Real-time UI 與型別（獨立元件）。
4. 主控整合 main/page、既有 Agent provider 生成、獨立計數分類驗收案例與文件。

每項先針對錯誤分支／狀態／資料關聯寫測試，再實作。收尾執行 pytest、tsc、lint、build，檢查實際 UI；模型準確率與實體相機驗收不得用 mock 結果冒充。

公開小型資料、真實模型與 Gemini 生成的重現方式另見[小型實測指南](../application-smoke-test.md)。
