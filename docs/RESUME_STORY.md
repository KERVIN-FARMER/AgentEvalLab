# AI／LLM 應用工程：履歷與面試故事

## 專案定位

**MedHarnessBench｜臨床 LLM 智能體評測與實驗工程**

可展示的能力是把模型呼叫做成可重現的應用流程：資料邊界、結構化輸出、
多種 agent harness 整合、失敗追蹤、盲測與事後評分。

以下為依程式、測試與 Git 紀錄整理的履歷草稿。選用自己實際負責、能解釋設計與程式的條目；
原始初始化作者與套件署名保留在 CREDITS.md，不預設整個專案由一人獨立完成。

## 中文履歷條目

**MedHarnessBench — LLM Agent 評測與實驗工程｜Python、MCP、SQLite、pytest、uv**

- 建置並整合多回合臨床智能體評測流程，在本機以 15 位病患、325 回合回溯資料進行實驗，
  串接模型 API 與多種 CLI harness，統一輸出結構化動作軌跡與評分產物。
- 實作決策時間點的資料視圖與 MCQ 獨立盲測流程，分離當前答案鍵、凍結題目及歷史上下文，
  以指紋驗證防止不相容的續跑與評分，並追蹤格式錯誤、逾時和供應商失敗。
- 以 219 項離線回歸測試驗證核心流程；核對 18 組歷史 MCQ 的題目／上下文／答案綁定，
  並重算 7 份既有分數。分析題幹缺少情境對結果的影響，釐清標籤一致率的解讀限制。

第三點包含本次整理與驗證工作的成果。若履歷專案日期早於這次整理，應調整日期或刪除後來才完成的數字。

## English résumé version

**MedHarnessBench — LLM Agent Evaluation Engineering**

- Built and integrated a multi-turn clinical agent evaluation workflow across a
  local retrospective corpus of 15 patient episodes and 325 decision turns,
  unifying model API and CLI harness outputs into structured trajectory artifacts.
- Implemented cutoff-safe views and independent MCQ testing with evaluator-key
  separation, frozen question/context fingerprints, compatible-resume checks,
  and explicit tracking of parsing failures, timeouts and provider errors.
- Validated the workflow with 219 offline regression tests, checked 18 historical
  MCQ artifact sets and reproduced seven saved score counts; identified missing
  question context as a confounder in interpreting model performance.

Use only the bullets matching your actual contribution. These describe project
engineering and retrospective-label agreement, not a clinically validated product.

## 90 秒面試講法

「我做這個專案時，想解決的是：臨床 LLM 的回答看起來合理，但我們怎麼知道評測本身可信？

第一個難點是資料時間線。病歷是回溯資料，如果把後來發生的治療或未來檢驗放進輸入，
評分就可能受到洩漏影響。所以我把每回合可見資料和 evaluator 的動作標籤分開，讓模型依當時資訊作答。

第二個難點是模型之外的失敗。我把輸出定成 JSON 協定，保留解析失敗、逾時和執行錯誤，
並把不同 agent harness 的結果放進共用軌跡格式。MCQ 則先凍結題目與選項、另外保存答案，再獨立收集作答。

最有代表性的發現，是某組題目在 question-only 得到 0/17，但查看輸入後發現，固定題幹沒有病患情境；
加上歷史 GT 的另一條件是 5/17。這兩個分數不能直接證明題目變難，也不是臨床準確率。
這讓我更重視檢查模型到底看到了什麼，以及每個分母包含哪些失敗。

最後，專案在本機涵蓋 15 位病患、325 回合，核心流程通過 219 項離線測試。
我也準備了不需要病患資料和 API 金鑰的合成示例，讓別人可以查看輸入、答案鍵與評分產物，並離線重算示例分數。」

依你實際負責範圍調整其中的「我」；團隊共同完成的部分可以改說「我們」。

## 面試追問可以怎麼回答

| 追問 | 可用的具體回答 |
| --- | --- |
| 為什麼同時有 deterministic scorer 和 LLM judge？ | 前者提供可重現的字串／動作匹配；後者處理另外定義的判斷。兩者語義不同，保留各自結果。 |
| 如何處理模型輸出不符合格式？ | 保存 parse status 與原始輸出；MCQ 不從解釋文字猜答案，把無效回覆和供應商錯誤分開計數。 |
| 怎樣避免答案洩漏？ | 結構上分離 safe view、題目和 evaluator 檔案，獨立請求並驗證凍結指紋。執行環境的讀取權限仍須另行審計。 |
| 有沒有證明臨床有效？ | 沒有。現在驗證的是工程流程、產物一致性和回溯標籤符合程度，尚需獨立臨床審查。 |
| 為什麼沒有公開完整資料？ | 公開版提供程式與合成示例；MIMIC-IV 衍生資料沿用來源的存取與再散布條件。 |
| 下一步會做什麼？ | 固定同一組經審查的輸入比較模型／harness，再量測成本、延遲及失敗率；目前沒有可引用的成本或效能改善百分比。 |

## 發送履歷前由本人確認

填上實際專案日期、合作背景與個人職責；準備親自解釋一個 safe-view 測試、
一次失敗追蹤及一次指紋不相容案例。只有自己能說明或確實參與的部分才使用第一人稱。
GitHub 的資料規模、測試數及結果限制應與履歷保持一致。
