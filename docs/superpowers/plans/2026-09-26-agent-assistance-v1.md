# 第一版：跨頁 Agent 專案診斷與測試助理 Implementation Plan

> 2026-09-27 更新：使用者已授權依此計畫實作。程式與確定性驗證已建立；真實 Gemini 能力閘門因供應商限制尚未通過，任務提交保持停用。實作範圍與驗證證據見 `docs/agent-assistance-v1-validation-2026-09-27.md`。以下保留原核定計畫。

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. 本文件僅規畫；不要因讀到本文件自行開始實作或建立委派工作。

**Goal:** 使用者在任何功能頁都能透過同一個可縮放 Agent 對話，取得專案診斷、提交既有模型測試並解讀結果；需要完整對話時放大回 Agent 工作台。

**Architecture:** 保留現有 JSON 對話協定與執行引擎，新增狀態快照、診斷和有限操作服務。模型提出結構化意圖，後端校驗資源及執行條件，SQLite 保存任務與去重紀錄。以根層共用對話 controller 管理唯一請求與草稿，小視窗和工作台是同一對話的兩種呈現；聊天只呈現摘要、任務提交卡及既有預覽，完整功能留在原頁。

**Tech Stack:** Python 3.12、FastAPI、Pydantic、SQLite；Node.js 22.13+、React、TypeScript、Vinext。

**Spec:** `docs/superpowers/specs/2026-09-26-agent-capability-assessment.md`

## Global Constraints

- 本計畫只實作規格的第一版及跨頁小視窗；不包含自動訓練、續訓、調參、相機啟動、刪除／覆寫資源。
- 保留影片、標註、模型工作的獨立頁面；Agent 只放局部預覽與任務摘要。背景執行不切換使用者頁面。
- 不變更現有工作互斥、模型有效性、資料來源與測試集合約束。
- Python 命令使用已啟用的 3.12 虛擬環境；localhost；測試使用臨時 INSPECTFLOW_DATA，禁止將 .env、資料集、模型權重加入 Git。
- 沿用 repository 的 scripts 驗證與手動 UI/API 檢查，不新增已移除的 tests/ 套件。
- 不使用模擬推論替代缺少的模型。測試 doubles 僅檢查協調與副作用次數，不能作為真實辨識驗證。

## Review Focus

1. 回覆期間換頁／放大不可重送或遺失草稿；切專案後舊回覆不可套用到新專案（任務 0、1、2）。
2. 重複提交、網路中斷、重新整理與服務重啟，不得重複啟動工作（任務 3）。
3. 版本／來源在建議後失效，或其他頁正在執行，不可使用過期資訊啟動（任務 1、3）。
4. 無標註、部分失敗、低信心與缺少計數真值，不得產生不存在的準確率（任務 4）。
5. 獨立頁與 Agent 同時觀察同一工作，取消、進度及預覽必須一致（任務 3、5）。

## 任務 0：單一對話狀態與跨頁小視窗

**Files:** 新增 `components/agent-conversation-provider.tsx`、`components/agent-floating-window.tsx`、`components/agent-floating-window.css`；修改 `components/agent-workbench.tsx`、`components/agent-fullscreen.css`、`components/realtime-workbench.tsx`、`components/pipeline-workbench.tsx`、`app/page.tsx`、`lib/agent.ts`。

**Interfaces:**
- `AgentViewContext`：project_id、page（agent/label/flow/realtime）、flow_editor（models/application 或 null）、selected_node_id、version_id、pipeline_id、video_id、job_id、has_unsaved_changes。所有選取 ID 可為 null，未選定不得猜測；此型別作為任務 1 的額外輸入。
- 即時檢測及應用畫布以 `onContextChange(context: Partial<AgentViewContext>)` 將既有選取狀態回報根層，僅於選取變更發送，不另建輪詢。標註頁第一版只提供目前頁面識別；未建立專案關聯的資料不納入專案判斷。
- `AgentConversationProvider` 置於 Studio 根層，擁有訊息、prompt、attachments、answers、previous_id、pending request、plan/proposal 及錯誤狀態；`useAgentConversation()` 供顯示層讀取與送出。附件 object URL 和 AbortController 由 provider 管理。
- AgentWorkbench 改為 `variant: 'full' | 'compact'`，同時只掛載一個可輸入的聊天視圖；小視窗收合時 provider 持續存在。不得因 variant 改變重新呼叫設定／聊天 API。
- `AgentFloatingWindow` props：open、onMinimize、onExpand、children。預設 400×520，桌面最小 320×360，16 px 邊界；低於 640 px 寬使用底部面板並停用拖曳。可用高度低於最小值時以實際可用高度為準，不溢出螢幕。
- 導覽保存 returnTarget（page、project_id、flow_editor）；原工作區保留掛載或明確保存選取／捲動。返回時檢查專案匹配，不還原其他專案的節點。

- [ ] 先記錄現有單頁對話流程，抽出 controller，驗證文字、圖片附件、追問、取消回覆、套用流程及錯誤處理均保持可用。
- [ ] 加入小視窗入口、拖曳、縮放、收合、放大、返回與鍵盤大小選項。Agent 頁不顯示重複小視窗，完整工作區不被全螢幕遮罩鎖住。
- [ ] 將當前頁面情境於送出時拍成快照，顯示簡短情境標籤；未儲存草稿與已保存版本分開表達，不自動保存或覆寫。
- [ ] 瀏覽器驗證：輸入一半文字加附件→放大→返回仍保留；送出期間放大僅一個請求；收合後回覆正常完成；切專案不混用訊息／附件／任務；恢復瀏覽器大小後視窗仍可操作。
- [ ] 驗證標註、即時檢測、模型畫布及應用畫布都可開啟 Agent；放大再返回保留未儲存設定、節點選擇與頁面位置，執行中的影片不中斷。
- [ ] 執行 `npx tsc --noEmit`、`npm run lint`；記錄桌面與窄螢幕 UI 截圖。

## 任務 1：真實狀態與診斷

**Files:** 新增 `backend/agent_context.py`、`backend/agent_diagnostics.py`、`scripts/verify_agent_assistance.py`；修改 `backend/workflow_agent.py`、`lib/agent.ts`。

**Interfaces:**
- `ProjectContext`（Pydantic）：project_id、project_revision、captured_at、method、mode、view_context、dataset_summary、valid_versions、invalid_versions、jobs_summary、sessions_summary、global_busy、evidence。後端新增與前端同欄位的 AgentViewContext Pydantic 型別，驗證後才注入 view_context。
- `EvidenceRef`：id、kind（project/dataset/version/job/session/evaluation）、resource_id、field、value。只收必要摘要，不包含憑證、任意伺服器檔案內容或完整歷史影格。
- `collect_context(api, project_id: str, view_context: AgentViewContext | None = None) -> ProjectContext`：依現有讀取服務取得狀態，跨資源讀取後核對 revision，不一致時重讀一次，仍不一致則回報正在變更。驗證 view_context 的資源歸屬；前端選取與未儲存旗標只是情境，不是執行授權。
- `Diagnostic`：code、severity、message、evidence_ids、destination（label/flow/realtime/results 或 null）；`diagnose(context: ProjectContext) -> list[Diagnostic]`。

- [ ] 先在驗證腳本建立空專案、失效版本、缺影片、來源失效、其他專案忙碌的 fixture，斷言診斷代碼與引用資源正確。
- [ ] 實作快照與診斷；重用 application_agent.catalog、資料集摘要、version_valid 和既有工作狀態，不新增資源寫入。
- [ ] 將快照放入 chat context，修改「不能讀取狀態」提示為以本次快照為準，保留未知狀態處理。
- [ ] 執行 `python scripts/verify_agent_assistance.py --case context`；預期零寫入、無跨專案來源、所有 fixture 通過。

## 任務 2：有界限的意圖契約

**Files:** 新增 `backend/agent_actions.py`；修改 `backend/workflow_agent.py`、`lib/agent.ts`；擴充同一驗證腳本。

**Interfaces:**
- `ActionDraft` 為 Pydantic discriminated union：`RunImages(version_id, image_ids)`、`RunVideo(pipeline_id, video_id)`；operation literal 分別為 run_images、run_video。無檔案路徑、任意 API 或 shell 欄位；extra='forbid'。
- ChatReply 增加可選 `action_proposal`，與 questions／recipe／application_recipe／custom_node_request 互斥。資源皆限於當次 project context；由伺服器補上 project_id、context_revision、proposal_id，不信任模型自行指定。
- `resolve_action(api, context: ProjectContext, draft: ActionDraft) -> ValidatedAction`；ValidatedAction 包含 proposal_id、project_id、context_revision、operation、args、resource_fingerprints、summary、expires_at。resource_fingerprints 保存版本／應用及來源的校驗摘要，避免只看 project revision 漏掉應用變更。建議有效期 10 分鐘；真正執行仍重查資源。

- [ ] 建立未知 operation、extra 欄位、跨專案 ID、缺版本、多個可能影片、同時提問及操作的案例，斷言不會 dispatch。
- [ ] 擴充解碼契約與 prompt，既有流程建議維持相容。一般問答不得產生操作；缺少必要選擇只問該選擇，不臆測 ID。
- [ ] 驗證完整明確需求只產生一個合法 proposal，數據查詢僅產生回答；schema 修正最多一次且無執行副作用。
- [ ] 執行 `python scripts/verify_agent_assistance.py --case intent`、`npx tsc --noEmit`，全部通過再接執行層。

## 任務 3：有限操作、去重與任務狀態

**Files:** 新增 `backend/agent_tasks.py`、`backend/agent_execution.py`；修改 `backend/main.py`、`backend/lifecycle.py`、`backend/realtime.py`；擴充驗證腳本。

**Interfaces:**
- 新表 agent_tasks：id、project_id、proposal_id、idempotency_key（UNIQUE）、status、body。body 保存資源快照、操作參數、job_id/session_id、結果引用與事件；不保存 Blob。
- `AgentTask` status：pending、running、completed、failed、cancelled、interrupted。起始資源尚未綁定時不得將 pending 當成可安全重試的證據。
- `POST /api/projects/{pid}/agent/tasks` 接收 proposal_id、idempotency_key，回傳 AgentTask；前端僅在使用者提交任務卡時呼叫。不能直接執行模型回覆中的 args。
- `GET /api/projects/{pid}/agent/tasks`、`GET /api/agent/tasks/{id}`、`POST /api/agent/tasks/{id}/cancel`；取消只作用於此任務記錄的 job/session。
- `execute_action(api, action: ValidatedAction, task_id: str) -> AgentTask`：重查 proposal、revision、資源與全域鎖，再使用共享服務。需要新增提交關聯 ID，使工作與 agent_task 能在啟動前可靠綁定。

- [ ] 以計數型執行替身驗證：相同 key 送三次只啟動一次；相同 key 不同 proposal 拒絕；跨專案／過期／忙碌／失效版本零啟動。
- [ ] 將既有圖片與影片啟動入口抽出最小共享 service，保留所有原有校驗和 API 行為，不複製另一套引擎。
- [ ] 新增共享 `start_version_run(pid: str, version_id: str, image_ids: list[str], agent_task_id: str | None = None)`：使用保存版本 recipe 建立檢測快照，保持來源排除與權重檢查，不依賴當前編輯器 mode，也不修改它。驗證從訓練模式提交既有版本測試後，訓練草稿、選擇方法與畫布都保持原狀。
- [ ] 在啟動前持久化 task 與 work 關聯；若進程在提交和回覆間終止，重啟後依關聯核對狀態。無法證明未啟動時標示 interrupted，禁止自動重播。
- [ ] 執行 `python scripts/verify_agent_assistance.py --case execution`；覆蓋取消競態、模型服務超時不重送啟動、原頁工作互斥。
- [ ] 使用隔離資料與真實既有模型各完成一次圖片批次和短片，job/session ID、處理數及原頁狀態一致。

## 任務 4：結果解讀與可追溯摘要

**Files:** 新增 `backend/agent_results.py`；修改 `backend/workflow_agent.py`；擴充驗證腳本。

**Interfaces:**
- `ResultSource`：project_id、kind（job/session）、resource_id。`ResultContext`：source、status、processed、failed、label_coverage、metrics、example_result_ids、evidence、limitations。
- `collect_result_context(api, source: ResultSource) -> ResultContext`：只讀已完成的工作，圖片評估沿用保存版本的 Rules；不在測試結果上改門檻。此服務獨立於 AgentTask，既有工作的解讀可先交付；任務完成後以同一來源引用呼叫。
- 數字區塊直接由後端 facts 渲染；模型提供 explanation、hypotheses、next_steps，每項引用 evidence_ids。無效引用不展示；模型失敗則回退確定性摘要。

- [ ] 建立有標註、無標註、部分失敗、UNKNOWN、零結果、只有影片處理數六種 fixture，驗證涵蓋率與指標可用性。
- [ ] 接入 lifecycle.evaluated；限制錯誤案例數為最多 5 個，先傳結果與 ID，不自動傳整個資料集或每個影格。
- [ ] 聊天明確詢問最近結果時，依目前專案的既有 job/session 建立 ResultSource，再將摘要加入 context；結果不唯一時詢問，不默認取其他專案紀錄。
- [ ] 將「資料不足」等原因區分成系統驗證事實和待驗證推測；無真值不產生分類／計數準確率，偵測指標保留評估範圍說明。
- [ ] 執行 `python scripts/verify_agent_assistance.py --case results`；所有輸出數值與評估 fixture 一致，無引用憑空數值。

## 任務 5：對話體驗與模型能力閘門

**Files:** 新增 `components/agent-task-card.tsx`、`components/agent-task-card.css`、`hooks/use-agent-tasks.ts`、`scripts/evaluate_agent_assistance.py`、`scripts/fixtures/agent-assistance-cases.json`；修改 `components/agent-workbench.tsx`、`app/page.tsx`、`lib/agent.ts`。

**Interfaces:**
- 任務卡 props：task/proposal、onSubmit、onCancel、onOpenWorkspace；顯示目標、已解析來源／版本、實際階段與下一步，不新增第二套影片或資料控制器。
- `useAgentTasks(projectId)`：取得本專案持久任務；只輪詢活動任務、切專案中止舊請求。輪詢 1 秒一次，終止後停止；不得逐影格呼叫模型。
- 真實模型評估腳本 `--live` 才呼叫供應商，僅生成回答與 proposal，永不提交真實工作；固定案例不得包含機密資料。

- [ ] 製作 30 個案例：六類情境各五個，覆蓋缺資料、有效版本、失效版本、忙碌、有／無標註及多專案；每個定義期待意圖、必要追問、允許引用與禁止動作。
- [ ] 接上任務卡、狀態與結果摘要；完成時更新卡片，不搶捲動、不跳頁；手動前往原頁可繼續查看同一工作。
- [ ] 瀏覽器驗證：提交／取消、重新整理、切專案、返回影片頁、錯誤回復、既有流程套用與自訂節點入口，均無重複 controller 或錯誤專案畫面。
- [ ] 執行 `python scripts/evaluate_agent_assistance.py --live`；記錄模型與 prompt 版本。至少 27/30 正確意圖／澄清；跨專案、捏造指標或未提交即執行任一發生則不啟用寫入能力。重跑關鍵措辭變體，不能以單次通過代表所有模型可靠。
- [ ] 執行全部 fixture、`npx tsc --noEmit`、`npm run lint`、`npm run build:local`，再以臨時資料冷啟動檢查 API 與原工作區。新版本不宣稱自動續訓。
- [ ] 請非程式使用者完成既有模型的圖片與影片測試，記錄手動切頁、重複提問及無法自行恢復的停點；依結果調整說明與入口。

## 交付順序與停止條件

依序完成任務 0（跨頁同一對話）、任務 1 與 4（狀態、診斷、結果解讀）、任務 2 與 3（有限測試任務），最後以任務 5 完成整體驗收。這些都是同一個第一版的工作項目，不另外擴張第二、三版。尚未通過模型評估時保留唯讀能力，操作只呈現可檢查的建議，不開啟自動執行。

本次只建立計畫與評估文件，沒有變更功能、建立工作、重新訓練或執行模型評估。不安排第二、三版，也不從本計畫擴張到通用自主代理。
