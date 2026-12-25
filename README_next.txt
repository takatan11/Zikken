既存の braille_written_cnn フォルダに Python 4ファイルを追加する。model.py と collect_manual_batch.py は既存のものを使用。上書き不要。
1. python check_dataset.py
   dataset_report/ に pattern_counts.csv, issues.csv, corrections.csv を作成する。入力ファイルは変更しない。
   SMALL_ROI は暫定的な解像度警告。NO_BATCH_METADATA は旧手動収集データにも出る。目視確認が必要。
2. python live_batch.py --rows 2 --cols 4 --demo --recalibrate
   四隅を選択し Enter。q 終了、r 再設定、p 現在のラベルを出力。DEMO は未学習モデル。
   --image "ファイル.png" で静止画でも試せる。固定位置・向きで使用。遮蔽や入力完了の判定は未実装。
   学習後: python live_batch.py --rows 5 --cols 15 --weights braille_baseline.pth --recalibrate
   自動読み取り: python live_batch.py --weights braille_augmented.pth --auto-read
   緑のガイドの打刻面をカメラに向ける。見えているマスを自動検出し、3回続けて同じ読みになったときに日本語を端末に表示する。
   行の途中の空白は保持する。□は判定が不確か、または対応する読みがないマス。p は現在の読みを表示、q は終了。
   JetsonでDroidCamを使う場合は --stream http://スマホのIP:4747/video を追加する。
   次の単語の予測を使う場合のみ、学習に使ったPython環境で python -m pip install "transformers>=4.50,<5" sentencepiece janome mozc-ffi==0.3.0 を実行する。
   文字だけで試す: python predict_words.py "あしたは"
   ライブ認識: python live_batch.py --weights braille_augmented.pth --auto-read --predict-words
   入力済みの読みが確定すると、続きの候補をかなと点字の組で端末に最大5件表示する。端末が点字文字に対応しない場合は点番号を表示する。
   周囲の空欄の判定が揺れても読みを表示する。文中の□は未確定の箇所で、候補は最初の□より前の読みを使う。
   予測時は端末の同じ位置に読みと候補を表示する。判定が揺れている間も前回の確定した読みで候補を表示し、p で現在の判定を確認できる。
   空白で区切ったまとまりの末尾の「わ」は、名詞に続く助詞と確認できた場合に限り、予測用に「は」として扱う。点字の読み取り表示は元の表記のまま。
   Mozcで読みを漢字かな交じりの表記に変換してから単語を予測する。変換できない場合は元のかなを使う。
   初回は日本語GPT-2モデルをダウンロードする。候補は実行した端末上で生成する。
   モニター向け画面: python live_batch.py --weights braille_augmented.pth --auto-read --predict-words --web-ui
   同じPCまたはJetsonのモニターでブラウザを開き、http://127.0.0.1:8765/ にアクセスする。
   左に読み取り画像、右に確定した読みと、かな・点字の候補を表示する。終了は実行した端末で Ctrl+C。
   JetsonとDroidCamで動かす場合は --stream http://スマホのIP:4747/video を追加する。
   保存画像で画面を試す場合はカメラの指定の代わりに --image "ファイル.png" を追加する。
3. python train_experiment.py --epochs 30
   python train_experiment.py --epochs 30 --augment
   それぞれ braille_baseline.pth と braille_augmented.pth に保存。検証精度で比較し、最終選択後だけテスト。
   python train_experiment.py --test --output braille_augmented.pth
   選択したファイル名を --output に指定。既存の train_unicode.py は変更しない。
   拡張は train のみ。上下左右反転なし。切り出しに余白があり、変換後も全6点が見えることを確認。
