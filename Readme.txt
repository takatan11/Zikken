★このファイルはルールや伝えたいことを書いて★
・ファイル構成は基本いじらない方針で行きたいけど、ファイルはとりあえずで作成しているから増やしたり削除したりしたいときは連絡したうえで。
・ちゃんと自分のブランチで作業して。


★それぞれのファイルの使い方★
camera.py データ集め、写真を撮る
main.py   三人が各々書いたファイルを結合させるファイル。シンプルなコードだけ書いて基本いじらない
model.py　点字の6点を認識するCNNのモデル構造を定義
translate.py 点字を日本語に翻訳する
hennkou


★画像認識関連の追加ファイルについて★

画像認識部分の開発に必要なファイルを追加しました。recognition ブランチで作業しています。

・legacy/camera_utils.py：1マス認識の旧デモ用カメラ処理
・legacy/live_recognition.py：1マス認識の旧デモ（ルートで python -m legacy.live_recognition を実行）
・collect_manual_batch.py：複数マスの一括切り出し・ラベル付け
・collect_sheet_batch.py：labels.csv を利用したデータ収集
・labels.csv：各用紙の打刻予定パターン
・check_dataset.py：データセットの確認
・train_unicode.py：CNNの学習・評価
・train_experiment.py：データ拡張あり・なしの比較実験
・augmentation.py：データ拡張
・live_batch.py：複数マスのリアルタイム認識
・README_manual.txt：データ収集方法の説明
・README_next.txt：学習・認識方法の説明

★補足事項★
・認識結果は、1～6番の点の有無を表す6桁の文字列（例：110100）として扱っています。
・撮影画像や学習済みモデルなどは、.gitignore でGitの管理対象から除外しています。
