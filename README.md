# LPX-MCP

PICZA LPX-250 と Dr.PICZA3 のシリアル通信を記録・解析して、最終的に MCP サーバー **picza-sensei**（PICZA先生）から LPX-250 を動かすための作業フォルダ。

- 確認済み：Dr.PICZA3 の「環境設定」→ 通信ポートは **COM9**
- 有力（LPXDrv.dll に埋め込まれた機種定義 `Name=NX-01` より）：**ComBaudRate=115200**、PacketSize=128、回転 1800 分割（0.2°）と平面の2モード、高さ方向 2032 @127dpi = 406.4mm（LPX-250 の仕様と一致）
- LPXDrv.dll の逆アセンブルで判明した、Dr.PICZA3 側のポート設定（静的解析のみ、実機では未確認）
  - **ふだんは 9600 bps / 8bit / パリティなし / ストップビット1**。スキャンのデータ転送中だけ `PC0,128,115200;` を送ってから 115200 に上げ、終わったら `PC0,50,9600;` で 9600 に戻す（詳しくは docs/protocol_notes.md）
  - フロー制御：**RTS/CTS と DTR/DSR の両方でハードウェアハンドシェイク**（fOutxCtsFlow・fOutxDsrFlow・RTS_CONTROL_HANDSHAKE・DTR_CONTROL_HANDSHAKE）、XON/XOFF なし
  - 入出力のバッファは 0x4000 / 0x1000、オーバーラップI/O。開いた後に EscapeCommFunction(SETDTR)、閉じるときに CLRDTR
  - 根拠：SetCommState の呼び出し元（0x10018cb0）と、通信オブジェクトのコンストラクタにある既定値（0x100181e8）。機種定義から変えられるのは ComBaudRate だけで、それ以外は既定値のまま
  - DSR も見ているので、ケーブルで DTR/DSR（DB9 なら 4/6）が未接続でも送信が止まる
- プロトコルの下調べ：docs/protocol_notes.md（ASCII で `;` 終端のコマンドと、ESC＋1文字の制御。実機では未確認）
- serial_bridge.py は、PC→実機の流れに `PC…;` が出てきたら、それを COM9 へ送り終えてから COM9 側のボーレートを切り替える（ログには `baud` 行が残る）。切り替えを止めるには `--no-follow-baud`、待ち時間は `--switch-delay`（既定 0.01 秒）。偽のポートでは確認したが、実機ではまだ確認していない

```
LPX-MCP/
  README.md
  requirements.txt
  tools/
    lpxlog.py         ログ形式（JSON Lines）の共通処理
    serial_bridge.py  Dr.PICZA3 と実機の間に入って中継しつつ全部記録する
    log_view.py       ログのタイムライン表示・統計・2本の差分
    replay.py         ログ中の PC→実機 メッセージを確認しながら実機へ送り直す
  captures/           キャプチャの保存先
```

## PICZA先生（MCP サーバー picza-sensei）

Dr.PICZA3 も DLL も使わずに、LPX-250 と直接話す MCP サーバー。中身は `tools/picza_sensei.py`、MCP の入り口は `tools/picza_sensei_mcp.py`。

道具：
- `status(port)`：9600 / 115200 のどちらにいても見つけて 9600 に戻し、機種と状態を返す（0 = 待機、1 = 動作中、32 = 通信エラーのビット。違う速さのバイトが届くと立つ）
- `scan(height_mm, angle_pitch_deg, z_pitch_mm, port)`：回転スキャン。点群を `scans/` に PLY で保存し、やりとりを `captures/` に記録する。**実機が動く**。1°・1mm で約10分
- `cloud_info(path)`：点群（.ply か Dr.PICZA3 の .pij）の点の数、高さと半径の範囲、格子の大きさ、ざらつき（mm）を返す
- `list_filters()`：使えるフィルターと、領域の指定のしかた
- `filter_cloud(path, steps, output_name)`：フィルターを順番にかけて、新しい PLY を `scans/` に保存する（元のファイルは残す）。各段に領域（`z_min`・`z_max`・`angle_from`・`angle_to`・`r_min`・`r_max`）を付けられる。フィルターは `remove_spikes`・`median`・`gaussian`・`bilateral`（段差や筋を残す）・`fill_holes`・`delete`・`remove_specular`（ツヤ面の鏡面反射のトゲだけ）。`remove_spikes` と `remove_specular` には上限 `max_mm` も付けられる。ならす前に `remove_spikes` をかける（ならすフィルターはトゲを段差とみなして残すため）。中身は `tools/picza_filters.py`

- `check_faces(path, mode)`：つやのある面でレーザーが跳ね返って測れていない所を見つけて、撮り直すスキャンを提案する（スキャナーは動かさない）。角度の根拠は `docs/protocol_notes.md`
- `rescan(path, scans)`：提案されたスキャンを実機で撮って、元のスキャンに重ねる。物を動かしていないことが条件
- `merge_clouds(paths)`：同じ物の複数のスキャンを、点ごとの信用度で重みをつけて 1 つにまとめる。中身は `tools/picza_merge.py`
- `make_mesh(path, gap, detail, solid, binary, output_name)`：スキャンからポリゴンメッシュを作って STL で保存する（Dr.PICZA3 の「ポリゴンメッシュを生成」を作り直したもの。下を参照）

### GUI（PICZA先生の画面）

`py -3.12 tools\picza_gui.py [開くファイル …]`。必要なもの：`py -3.12 -m pip install pyside6 pyqtgraph PyOpenGL numpy scipy matplotlib open3d trimesh ezdxf pyserial` と Seiton UI（`~/seiton-ui`）。Dr.PICZA3 と同じ並び（メニュー：ファイル・編集・表示・選択、ツールバー：標準・編集／選択・表示）に、視点とスキャナーのツールバーを足したもの。Dr.PICZA3 のヘルプ（DrPICZA.chm）に書かれた働きを、今の手法で作り直している。

| Dr.PICZA3 の機能 | PICZA先生でのやり方 |
|---|---|
| ポリゴンメッシュを生成（隙間・細部の再現力・ソリッド化） | 回転スキャンなので点の外向きがわかる。それを使ったポアソン再構成（Open3D）。隙間＝スキャン点からどこまで面を残すか、細部＝再構成の細かさと形を保った面の削減。ソリッド化＝上下にふたの点を足して閉じた立体にする（体積も出る） |
| 不正面を除去（スキャン方向と面の角度・稜線の長さ） | 同じ考え方。スライダーを動かすと、消える所を「ここやで」でその場に示す |
| ノイズ除去 | トゲを外してから、段差を残してならす（選んだ範囲があればその部分だけ） |
| 凹凸反転・ミラー | 高さ（Z）・左右（X）の反転 |
| 選択（矩形・楕円・多角形） | 同じ。Shift で追加、右クリックで解除。選んだ点は Del で消せ、エクスポートも選んだ範囲だけになる |
| 表示（点群・ワイヤーフレーム・隠線消去・レンダリング、エッジ、座標値と距離、スキャンリスト、オプション） | 同じ。加えて 6 方向の視点（Ctrl+1〜6）、平行投影（T） |
| エクスポート（STL・DXF・点群） | STL（バイナリ／テキスト）・DXF（3D 面）・点群テキスト（カンマ／スペース／タブ）・PLY |
| プレビュー（スキャン範囲） | 同じ命令（全高、`PT9,40;`・`SD4;`）で粗くスキャンし、空の周が 2 つ続いたら `ESC C` で止める（Dr.PICZA3 の記録と同じ動き）。スキャンの窓に横から見た形を出し、てっぺんの少し上に高さを合わせる。緑の線をドラッグして高さを変えられる |
| 開く（.pij） | 1 つの .pij に入った複数のスキャンを、スキャンリストに 1 つずつ並べる |

スキャン中は、受け取った周から順に立体表示に出す（いま届いた周は緑）。「表示 → シリアルモニタ」（F8）では、スキャナーとやりとりするバイトを黒地に緑で流して見せる（PC が送ったものは明るい緑、スキャナーの返事は暗い緑。`captures/` に残るものと同じ）。

スキャンリストは自動保存する（`autosave/session.npz`）。スキャンを読み終えたときや編集したときにその場で書き、ほかの変更（名前・表示の切り替え）も 30 秒ごとに見て拾う。PICZA先生が落ちたら、次に起動したときに「戻しますか？」と聞く（「いいえ」なら `session.prev.npz` に移す）。ふつうに閉じたら消す。

ほかに「フィルター」（F7）：とんがり具合の分布を見て消す範囲を選び、トゲの固まりごとに消す／残すを決められる。アイコンは Dr.PICZA3 の絵柄を SVG で描き直したもので、ダーク／ライトに合わせて色が変わる。

重ねた立体の穴と理由（編集メニュー）：

- 「重ねて立体にする」：表示しているスキャンを、裏表のある薄い物もそのままポリゴンメッシュにする。
- 「穴を撮り足す…」（F10 キー）：穴を「同じ台の角度で撮れるもの」ごとに 3 グループまで（G1、G2…）にまとめ、抜けた原因と時間を出す。撮るグループにチェックを入れるだけでよく、開けば穴 1 つずつ（H1、H2…）も選べる。どこからも見えない穴と、光が通り抜けたので元から開いていると判断した所は別にして、撮らない。「気になる所を囲む」で好きな所も指定できる（A1、A2…）。撮ったら立体を作り直す。見える見込みは、いまの形から光の通り道を計算した予想で、実測ではない。
- 「選んだ理由を見る…」（F11 キー）：面を F1、F2…、スキャンを S1、S2…の番号で呼び、面ごとに「S1 は主に使います。正面に近いからです。S4 は使いません。0.31 mm 食い違っているからです。」のように出す。
- 穴と理由は、立体を作ったときの記憶を使う。PICZA先生を閉じたり、自動保存から戻したりした後は、もう一度「重ねて立体にする」。

コードの分け方：`picza_gui.py`（画面）、`picza_view.py`（立体表示と選択）、`picza_dialogs.py`（窓）、`picza_doc.py`（スキャンリストと元に戻す）、`picza_mesh.py`（ポリゴン化・不正面・書き出し）、`picza_filters.py`（フィルター）、`picza_merge.py`（あかん面・撮り直し・重ね合わせ）、`picza_holes.py`（穴探し・見える角度・選んだ理由）、`picza_icons.py`（アイコン）。Dr.PICZA3 にあって、まだないもの：再スキャン（範囲指定の命令 IW2 の読み解きが要る）、平面スキャン、PIX 形式、.pij への保存、印刷。

通信ポートは GUI の「ファイル → 環境設定…」で選ぶ（見つかった COM の一覧から選ぶか、打ち込む）。選んだポートはステータスバーの右端に出て、次に開いたときも使われる。

このフォルダで Claude Code を開くと、`.mcp.json` からサーバーが読み込まれる（最初に一度、使ってよいかを聞かれる）。MCP サーバーの通信ポートは、`--com` → 環境変数 `LPX_PORT` → GUI の環境設定で選んだもの → COM9 の順に決まる。

### ネットワーク越しに使う（MCP over HTTP）

スキャナーをつないだ PC で：
```bat
py -3.12 tools\picza_sensei_mcp.py --http
```
- 既定はすべてのネットワークの 8765 番で待ち受ける。変えるには `--port 9000`（または環境変数 `PICZA_HTTP_PORT`）、待ち受けるアドレスは `--host`（自分の PC だけなら `127.0.0.1`）。シリアルポートは `--com COM5` でも指定できる
- 合言葉（トークン）が要る。`--token` か環境変数 `PICZA_TOKEN` で決める。どちらもなければ初回に作って `.picza_token` に保存する（リポジトリには入れない）。起動時に URL とトークンが表示される
- トークンなし・違うトークンの要求は 401 で断る。`scan` は実機を動かすので、トークンは人に見せない。Windows のファイアウォールで、そのポートの受信を LAN（プライベート）だけに許可する

別の PC の Claude Code からは、その PC の `.mcp.json` に：
```json
{
  "mcpServers": {
    "picza-sensei": {
      "type": "http",
      "url": "http://<スキャナーの PC>:8765/mcp",
      "headers": { "Authorization": "Bearer <トークン>" }
    }
  }
}
```
ファイル名を受け取る道具（`cloud_info`・`filter_cloud`・`make_mesh`）が読み書きするのは、スキャナーの PC の `scans/` にあるファイル。

コマンドラインから直接：
```bat
py -3.12 tools\picza_sensei.py status --port COM9
py -3.12 tools\picza_sensei.py scan --port COM9 --height 632 --pitch 5 5
```
（コマンドラインでは高さとピッチを機械の単位で渡す：高さ 0.2mm、角度 0.2°、高さピッチ 0.2mm）
## 0. 準備

```bat
cd %USERPROFILE%\LPX-MCP
py -3.12 -m pip install -r requirements.txt
```

### com0com（仮想シリアルペア）

Dr.PICZA3 と実機の間に割り込むための仮想 COM ペアを作る。インストーラは自分で入手すること（x64 版は署名済みの 2.2.2.0 を使う。署名なし版は Windows 10/11 で弾かれる）。

インストール後、com0com のフォルダで管理者権限のコマンドプロンプトを開いて実行する：

```bat
setupc install PortName=COM20 PortName=COM21
```

- COM20：Dr.PICZA3 につなぐ側
- COM21：serial_bridge.py が開く側

**この PC での実際（2026-12-15）**：署名済みの 3.0.0.0 を入れた。インストーラーが **COM10 ⇔ COM11**（CNCA1/CNCB1）の組を作っていたので、名前は変えずにこれを使う。COM10 が Dr.PICZA3 側、COM11 が中継側。データも DTR→DSR/CTS/DCD も、つながっていることを確認済み。以下の COM20/COM21 は COM10/COM11 に読み替える。

## 1. 先に通信条件を確定させる

**ボーレートなどを間違えたまま中継すると、実機にゴミが届いてエラー停止（オレンジ点滅）する。** 当てずっぽうで試すのはやめて、先に次のどちらかで確定させる。

1. ロジアナで直結の TX/RX を取る（Dr.PICZA3 → COM9 のまま、普通に接続操作だけする）。ビット幅からボーレート、パリティ、ストップビットが決まる。RTS/CTS と DTR/DSR も一緒に取っておくと、フロー制御の有無もわかる。
2. マニュアルや本体の DIP スイッチ・設定表に書いてある条件を確認する。

## 2. キャプチャ

1. Dr.PICZA3 の「ファイル → 環境設定 → 通信ポート」を **COM20** に変える
2. 中継を起動する（条件は手順1で確定させた値に置き換える）
   ```bat
   py -3.12 tools\serial_bridge.py --host COM21 --device COM9 --baud 9600 --parity N --stopbits 1 --label connect
   ```
3. Dr.PICZA3 で操作する。中継のウィンドウに文字を打って Enter を押すと、ログにマーカーが入る（例：`SCAN押した`）
4. Ctrl+C で止めると `captures\<日時>_<label>.jsonl` に保存される
5. 終わったら Dr.PICZA3 の通信ポートを COM9 に戻す

### 取る順番（1操作につき1ファイル）

| label | 操作 |
|---|---|
| `connect` | Dr.PICZA3 の起動から実機を認識するまで |
| `settings_a` / `settings_b` | スキャン設定を開いて閉じる。ピッチなどを1項目だけ変えて2回取る |
| `scan_small` | 小さい範囲・粗いピッチでスキャンして完了まで |
| `scan_abort` | スキャンを開始して、途中で止める |
| `table` | 回転テーブルだけを動かす操作があれば、それだけ |
| `scan_plane` / `scan_cylinder` | 平らな板と円柱をスキャンする（形がわかっているもので点群との対応を取る） |

1つのファイルに1つの操作だけが入るように取ると、差分で意味が割れやすい。

## 3. 解析

```bat
py -3.12 tools\log_view.py captures\XXXX_connect.jsonl
py -3.12 tools\log_view.py captures\XXXX_connect.jsonl --hex
py -3.12 tools\log_view.py captures\XXXX_scan_small.jsonl --summary
py -3.12 tools\log_view.py --diff captures\XXXX_settings_a.jsonl captures\XXXX_settings_b.jsonl
```

- `->` は PC→実機、`<-` は実機→PC
- `--summary` の printable の割合で、ASCII のコマンドなのかバイナリなのかの当たりがつく
- 同じ向きで `--gap` 秒（デフォルト 0.02）以内に続いたチャンクは、1つのメッセージにまとめて表示する

## 4. 再現テスト

```bat
py -3.12 tools\replay.py captures\XXXX_connect.jsonl --list
py -3.12 tools\replay.py captures\XXXX_connect.jsonl --port COM9 --rtscts --dsrdtr --only 0 1
```

- デフォルトでは1通ずつ内容を表示して y/n を聞いてくる。`--yes` は中身がわかってから使う
- 最初は `connect` の先頭など、動きが出ないものから試す。スキャン開始系は最後にする
- 実機が返したものは `captures\*_replay.jsonl` に残る
- 実機がオレンジ点滅で止まったら、その場で中断してリセットしてから再開する

## 点ごとのレーザーの向き

スキャンした PLY には、点ごとに「その点からレーザーへ向かう単位ベクトル」が `vx vy vz` で入る。
どの向きから見えた点かが後からわかるので、面の裏表を決めたり、軸の向こう側の点を正しく読み戻したりできる。
回転か平面かは `comment picza rotary` / `comment picza plane` でわかる。マージした点群は、1点がいくつもの向きから
できているので付けない。前に保存した PLY も、これまでどおり読める。

## 通信が欠けたとき

パケットが途中で欠けたり壊れたりしたら、`ESC D` で同じパケットを送り直してもらって続ける（最大3回）。
そのたびに `captures\faults.jsonl` に、届いた中身・正しい中身・欠けた場所・Windows のエラーフラグ・信号線の状態を残す。
GUI、MCP、コマンドのどれでスキャンしても記録される。

```powershell
py -3.12 tools\picza_faults.py
```

欠けた一覧と、その前後に Windows が記録したイベント（ディスクのエラーなど）が出る。`--backfill` を付けると、古い記録からも拾う。

## メモ

- やることは TODO.md にまとめてある（RTS/CTS 未接続ケーブル問題、リセット線の引き出しなど）
- serial_bridge.py の信号線の中継は、com0com のデフォルト結線（RTS→CTS、DTR→DSR/DCD）を前提にしている。結線を変えた場合は `mirror_lines()` を直すこと
