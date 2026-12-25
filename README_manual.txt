点字の一括撮影・手動ラベル付け（ランダム生成なし）

【配置】collect_manual_batch.py と train_unicode.py を既存の braille_written_cnn に置く。
既存 model.py が学習に必要。legacy/camera_utils.py は旧デモで使用する。
Python 3.11、OpenCV (GUI対応)、NumPy、PyTorch が必要。

【撮影】
python collect_manual_batch.py train A02 --rows 2 --cols 4
A02 は実際の用紙のID。同じ物理用紙は同じIDとsplitを使用する。
カメラ画面で f を押して撮影。q は終了。元画像はすぐ保存される。
四隅の「1マス分」を左上、右上、左下、右下の順で選び、各回 Enter。
行/列が1の場合は必要な角のみ選択。途中に行や列を飛ばさない。
6点の全位置と少しの緑の枠を含める。切り出し枠を全て確認し Enter、r は再設定。
以後同じ行列数の座標が再利用されるが、必ず確認。位置が変わったら r または --recalibrate。
撮影は1920x1080を要求するが実際の解像度は機器依存。プレビュー縮小は保存画質に影響しない。
Windowsではカメラ1/MSMF、Linuxでは0/V4L2。--camera-id で上書き可能。

【点番号】
標準ラベル順は1,2,3,4,5,6。既定は打刻面（カメラが鏡像でない場合）。
カメラ画像左列: 4,5,6 / 右列: 1,2,3。
読み面を撮影する場合 --face read、鏡像カメラの場合 --mirror。
これらはラベル表示の向きを指定するだけで、画像自体は反転しない。
学習画像は面・向きを揃え、既存画像もラベルを確認すること。
行・列番号は画像上の左上からの順（点字を書く順番とは別）。

【ラベル確認】
クリックで選択、1〜6で点のON/OFF、0で未打刻を明示、Enterで承認して次へ。
UNSETは未入力で、白紙とは違う。未入力のまま承認できない。
x は遮蔽（別保存）、b は画質不足や範囲外（元画像だけ残す）、g は選択マスの範囲を調整。
n/p は次/前、u は未確認、a は現ページのラベル入力済みのマスのみ一括承認（目視確認後）。
s は全マス処理後に保存、q/Escは中止（元画像は残る）。

【任意：班員からラベル表を受け取る場合】
CSVを行列に合わせ、カメラ画像の左から右、上から下の順で記述。
例: labels_example.csv (2行4列、サンプルであり実際の打刻に合わせて書き換える)
python collect_manual_batch.py train A02 --rows 2 --cols 4 --labels labels_example.csv
Excelでは先頭0が消えないよう文字列扱いにする。全セルを目視確認して修正する。

【保存】
dataset/train/A02/  : 承認済みの切り出しPNG（ファイル名先頭6桁がラベル）
raw_images/train/A02/ : 元画像PNGとJSON（各座標・ラベル・状態）
occlusion_images/train/A02/ : 遮蔽したマス。通常学習には入らない。
calibration/ : 再利用する座標。

元画像だけ保存: python collect_manual_batch.py train A02 --raw-only
保存済み元画像から再切り出し: python collect_manual_batch.py train A02 --rows 2 --cols 4 --image "元画像のパス"
再切り出し時は同じ物理用紙のsplit/IDを維持し、同一撮影の重複を学習データに入れないよう注意。

【学習】
python collect_manual_batch.py val V01 --rows 2 --cols 4
python collect_manual_batch.py test T01 --rows 2 --cols 4
学習・検証・テストは異なる物理用紙を使う。trainの各点に陽性・陰性が必要。
python train_unicode.py --epochs 30
python train_unicode.py --test
既存 model.py を使用。braille_written.pth が保存される。調整はvalで行いtestは最終評価。
リポジトリのルートで python -m legacy.live_recognition を実行すると、1マス認識の旧デモを試せる（日本語変換は一部の文字のみ）。

【制限】四隅の補間は固定した規則格子を前提とする。ずれがあれば再設定または個別調整。
完全自動のマス検出、打刻判定、遮蔽判定は未実装。カメラ・GUI実機動作は未確認。
