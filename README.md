# 積んだブロックを2個まとめて運ぶロボットアーム

日本語 · [English](README.en.md) · [中文简介](#中文简介)　｜　[映像と位置データを再生](https://fengmc2001.github.io/ja/physical-ai/) · [動画70.5秒](https://www.youtube.com/watch?v=hS34eNkm5VM) · [説明資料（4ページ）](delivery/説明資料_PAI最終課題_shigin123.pdf) · [実行記録](examples/validated_multistep_run/)

青と黄色を別々のトレーに置き、青を押し出して、その上に黄色を積みます。最後は重ねたまま2個を運びます。途中で赤いブロックを動かすと失敗です。

初期画像と、日本語・英語・中国語を混ぜた1つの指示を Qwen3-VL に渡し、生成された手順を Genesis のロボットアームで実行しました。

[![青と黄色のブロックを分けて置き、積み重ねて一緒に運ぶ様子](docs/recorded-run.gif)](https://fengmc2001.github.io/ja/physical-ai/)

*実際のシミュレーション記録を約12倍速で再生。[等速の記録](examples/validated_multistep_run/simulation.mp4)もあります。*

東京大学大学院工学系研究科 松尾・岩澤研究室の公開講座 [Physical AI 応用編1](https://weblab.t.u-tokyo.ac.jp/lecture/course-list/physical-ai/advanced1/)（2026 Summer）の最終課題です。2026年11月に修了しました。制作は個人で行いました。

## どこまでをモデルに任せたか

Qwen3-VL-8B-Instruct が決めるのは、どのブロックを、どの順番で、どう動かすかです。[実際の出力](examples/validated_multistep_run/inference/plan.json)の4番目は「青の上に黄色を積む」という指示でした。

```json
{"action": "stack", "object_id": "yellow_block", "support_id": "blue_block"}
```

[検査処理](src/vla_trial/schema.py)で操作名と引数を確認し、未登録の物体や赤いブロックを使う手順を弾きます。[制御コード](src/vla_trial/simulation.py)では、各操作の前にシミュレータから物体の現在位置を取得し、逆運動学で関節角を求めます。2個をまとめてつかめるよう、Franka Panda の[指先を延長](src/vla_trial/finger_extensions.py)しました。

位置を毎回読み直すのは、操作のたびにブロックが動くからです。[同じブロックを3回つかむ例](examples/additional_repeat_run/actions.json)では、1回目の操作で中心が約163 mm 移動し、同じ命令でも次につかむ場所が変わりました。

## 搬送中に崩れなかったか

最終画像が正しくても、運ぶ途中でずれた可能性は残ります。そこで、動作の開始・終了時刻と1,202点の位置履歴を照合し、[事前に決めた条件](configs/tasks/multistep_stack_mixed.json)で判定しました。

| 確認したこと | ブロックの配置を固定した1試行 |
| --- | ---: |
| 5段階の操作に対する判定 | 7項目すべて通過 |
| 青を押し出した距離 | 175.989 mm |
| 搬送中の2個の中心の最大水平ずれ | 0.266 mm（389点） |
| 赤の初期位置からの最大変位 | 0.001 mm 未満 |

モデルの追加学習は行っていません。制御にはシミュレータの座標を使っています。実機での動作や、配置・言語を変えたときの成功率は未検証です。[開発中の失敗記録](examples/validated_multistep_run/trial-summary.json)は正式な試行と分けて残しました。

## 手元で判定を再現する

Python 3.11〜3.13の標準ライブラリだけで、保存したデータを再評価できます。GPU やモデルのダウンロードは不要です。

```sh
git clone https://github.com/Fengmc2001/vla-trial-physical-ai-2026.git
cd vla-trial-physical-ai-2026
python3 scripts/verify_demo.py
```

最後の `protected_object_moved (expected)` は確認用のテストです。履歴のコピーで赤を一瞬だけ30 mm 動かし、最終位置が元に戻っていても違反を検出できるかを調べます。元の記録は変更しません。

[判定ロジック](src/vla_trial/evaluation_multistep.py) · [次の比較実験の設計](docs/evaluation-plan.md) · [実行環境と GPU での手順](docs/TECHNICAL_REFERENCE.md) · [中文使用说明](docs/USER_GUIDE_ZH.md) · [出典](THIRD_PARTY_NOTICES.md)

## 中文简介

松尾·岩泽研究室公开课「Physical AI 応用編1」的结课项目，个人独立完成。把初始画面和一条日、英、中三种语言混写的指令交给 Qwen3-VL 生成操作步骤，再由 Genesis 里的仿真机械臂执行：先把蓝块和黄块分开放，再把黄块叠到蓝块上，最后一起搬走。

正式试验只做了一次，场景固定，七项判定全部通过；没有在真机上测试。运行记录已经保存，不用 GPU 就能重新核对。[中文使用说明](docs/USER_GUIDE_ZH.md)
