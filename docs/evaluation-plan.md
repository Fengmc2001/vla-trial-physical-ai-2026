# 配置と言い回しを変える実験 / Varying layout and wording

[日本語トップ](../README.md) · [English overview](../README.en.md)

## 日本語

**実験計画。以下の 18 条件はまだ実行していません。** 公開済みの混合言語の試行は参照用として分けておきます。

「指示を言い換えると動作の選び方が変わるか」と「正しい手順でも、物体の位置によって動かせなくなるか」を別々に調べます。

1. 元の配置に加え、青の初期位置だけをずらす配置と、黄色の初期位置だけをずらす配置を用意します。事前に干渉や可動域を確認し、座標を固定します。
2. 各配置で、日本語・英語・中国語の 3 言語について、意味の等しい 2 通りの指示を使います。画像は配置ごとに共通とし、モデルの版、推論設定、制御パラメータを固定します。
3. 同じ配置で、人が用意した正しい手順も同じ制御器で実行します。最初の 2 個の配置順はどちらでも正解です。許可された操作でも目的を満たさない手順は、計画の誤りとして記録します。
4. 計画が不正、操作が未完了、位置条件を満たさない、実行前に停止した、という場合を分けます。保護対象の移動は個別に報告します。全試行数、実行に至った数と成功数を併記します。

既存の実行コードは指示が変わると `custom_task_unscored` を返します。言い換え課題には、意味と採点条件の対応を事前にレビューした専用の課題定義が必要です。未採点を成功に数えません。

## English

**This is a proposed study. None of the 18 conditions has been run.** The published mixed-language example stays separate.

I want to distinguish two causes of failure. Does a paraphrase change the plan? Can the controller still execute a correct plan when a block moves?

- Use the original layout, a layout with only blue moved and one with only yellow moved. Check reachability and collisions before fixing the coordinates.
- For each layout, use two equivalent instructions in each of Japanese, English and Chinese. Hold the input image fixed within a layout, along with the model revision, decoding settings and controller parameters.
- Run a hand-written reference plan through the same controller in each layout. Accept either order for the two initial placements. A plan can pass validation and still choose the wrong operation.
- Report invalid plans, incomplete actions, geometric failures and pre-execution stops separately. Flag red-block movements independently. Give counts for attempted, executed and successful runs.

The current runner marks changed instructions `custom_task_unscored`. Each new prompt needs a reviewed mapping to its intended task and scoring rules before running this comparison. Unscored attempts stay out of the success count.
