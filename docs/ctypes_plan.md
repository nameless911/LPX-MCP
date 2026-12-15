# 案：LPXDrv.dll を ctypes で直接呼ぶ

LPXDrv.dll と DrPICZA.exe の静的解析だけで調べた。**まだ一度も呼んでいない**。

## 結論

**できる見込みは高い。** ただし、**32bit の Python が必要**（今入っているのは 64bit の 3.12 だけ）。

- DrPICZA.exe 自身も `LoadLibraryA("LPXDrv.dll")` ＋ `GetProcAddress` で関数を名前で取り出して使っている（クラス名 `CLPXDrvIf`）。ctypes から呼ぶのとまったく同じ形
- 呼び出し規約は **stdcall**（`WinDLL` で読み込む）。引数のバイト数は、同じフォルダにある `MDX40ADrv.lib`（同じインターフェースのインポートライブラリ）に、修飾名として残っている
- 通信のこまごました処理（9600↔115200 の切り替え、パケット、フロー制御、状態の確認）は、すべて DLL がやってくれる。プロトコルを自分で作り直さなくても、スキャンまで行ける

## 関数の一覧

`@n` は引数のバイト数（MDX40ADrv.lib より）。「実体」は LPX クラスの仮想関数テーブル 0x1003d84c の中身。

| 関数 | 引数 | 分かったこと |
|---|---|---|
| GetDrvVersion | @0 | |
| IsMeasureSI / SetMeasureSI | @0 / @4 | 単位系（mm／inch）の切り替えらしい |
| GetIOPortName | @12 | レジストリの `HARDWARE\DEVICEMAP\SERIALCOMM` から COM ポートを列挙する |
| SelectIOPort / GetIOPortState / SetIOPortState | @4 | 通信オブジェクトにそのまま渡す |
| Open / Close | @0 | 通信オブジェクトの Open/Close |
| BeginGetFirmVersion / GetFirmVersion / EndGetFirmVersion | @8 / @12 / @0 | |
| InitPicza | @4 | 内部の状態をリセットして、基底クラスの初期化を呼ぶ。引数はおそらく HWND かフラグ |
| ShowScanParamDialog | @4 | **DLL が自分で「スキャン設定」ダイアログを出す**（引数はおそらく親 HWND） |
| GetNumberOfScanModes | @0 | 機種定義の ScanModes（LPX-250 は 2：回転・平面） |
| GetScanModeInfo | @12 `(index, buf, size)` | buf が NULL なら必要なサイズ **0x98（152バイト）** を返す。それ以外は min(size, 152) バイトをコピーする |
| GetScanParam | @12 `(mode, buf, size)` | 構造体の**先頭4バイトが自分のサイズ**（cbSize 型）。buf が NULL ならそのサイズを返す |
| SetScanParam | @8 `(mode, buf)` | 「今のモード」を mode にして、そのモードの設定に buf を取り込む |
| GetScanDataResolution | @8 | モード情報から3軸の分解能を返す（0x10009f00） |
| DoScanning | @8 `(mode, param)` | param が NULL でなければ、先に SetScanParam。それからスキャン本体（0x1000b9f0）を呼ぶ。**終わるまで戻らない（同期）らしい** |
| StopScanning | @0 | |
| GetScanData / GetRawScanData | @8 `(buf, max)` | Raw は **(x, y, z) の int32 の3つ組の配列**。buf が NULL なら必要なバイト数。読み終えると内部のリストを解放する |
| GetScanDataEx / GetRawScanDataEx | @8 | LPX 独自。中身は未解析 |
| GetStatus | @4 `(int *out)` | ポートを開いて `ESC S` を送り、状態を受け取って、ポートを閉じる |
| GetViewStat / SetViewStat | @4 | GetViewStat は 1 を返すだけ |
| MoveSensor | @8 | |
| GetEstimatedProcessTime | @12 | 通信して所要時間の見積もりをもらう（`OY;` を使う） |
| DoEasyScanning | @4 | **常に 0 を返す（LPX では使えない）** |

## 呼ぶ順番（推測）

```
dll = ctypes.WinDLL(r"C:\Program Files (x86)\Dr.PICZA3\Program\LPXDrv.dll")   # 32bit Python で
SelectIOPort(...)            # COM9 を指定（引数の形は未確認）
InitPicza(&cfg20)            # 20バイト構造体へのポインタ。実機に FW 版を問い合わせる（下記）
n = GetNumberOfScanModes()
GetScanModeInfo(i, buf, 152)
size = GetScanParam(mode, None, 0); GetScanParam(mode, buf, size)
# buf を書き換える（範囲・ピッチなど）
DoScanning(mode, buf)        # 戻るまで待つ
nbytes = GetRawScanData(None, 0); GetRawScanData(buf, nbytes // 12)
```

## 実機なしで安全に確かめられること（32bit Python を入れたら）

ポートに触らない（はずの）関数だけを使う。

1. DLL を読み込むだけ（DllMain が何をするかを見る）
2. `GetDrvVersion` / `GetNumberOfScanModes` / `GetScanModeInfo` / `GetScanParam` / `GetScanDataResolution`：メモリの中身を返すだけ
3. **構造体の意味の割り出し**：`ShowScanParamDialog(0)` でダイアログを出して、値を1つだけ変えて OK する。その前後で `GetScanParam` を比べれば、フィールドの位置がわかる（ただし「プレビュー」は実機を動かすので押さない）

`Open` / `GetStatus` / `DoScanning` / `MoveSensor` / `GetEstimatedProcessTime` は実機と通信する。人がそばにいるときだけ呼ぶ。

## 実際に呼んでみた結果（2026-12-15、実機なし）

32bit Python：`C:\Users\think\py32\python.exe`（python.org 公式の 3.12.10 埋め込み版 win32 を展開しただけ。インストーラーは使っておらず、PATH も変えていない）。試したスクリプトは scratchpad の `ct\probe.py`。

**InitPicza を呼ぶ前は動かない。** `GetNumberOfScanModes` が `[this+0x20]`（機種定義）を読んで、NULL 参照で落ちる。

InitPicza について分かったこと（0x10009d90 → 基底の初期化 0x1001cd40）：
- 引数は HWND ではなく、**20バイトの構造体へのポインタ**。中身は `[this+0x2c..0x40]` に写される。0 を渡すと落ちるはず。中身の意味は未解析で、今回は全部 0 で通った
- 途中で仮想関数 +0x30（0x1001c940）を `(0, 0, 5000)` で呼ぶ。これは**実機にファームウェアの版を問い合わせて機種を判別する処理**（別スレッドで通信して、最大 5 秒待つ。`"V%d %s"`）。**普通に呼ぶとポートを開いて通信する**
- ただし、**Shift と Ctrl が押されていると通信しない**。機種名は文字列リソース 106、版は 100 として、オフラインで進む
- この抜け道は、自分のスレッドのキー状態を `SetKeyboardState` で書き換えるだけで使える（本物のキー入力は送らない）。これで実機なしに初期化できた

呼んだ結果（すべて正常に戻った）：

| 呼び出し | 結果 |
|---|---|
| GetDrvVersion | 0x9c |
| IsMeasureSI | 1 |
| GetNumberOfScanModes | 2 |
| GetScanModeInfo(0/1) | 152 バイト。**中身があるのは先頭 0x50 バイト（int32 × 20）だけ**。残りは初期化されていないメモリ |
| GetScanParam(0) | 88 バイト |
| GetScanParam(1) | 256 バイト |
| GetScanDataResolution(mode, int[3]) | 1 を返し、(1016, 1016, 127) |

ScanModeInfo の先頭 20 個（int32）：
- mode 0：`0,1,0,0, 1800,127,1016,0, 0,-1200,1800,2032, 5120,17,1,1, 0,1800,300,9200`
- mode 1：`0,0,0,0, 1016,127,1016,-4600, 0,-1200,4600,2032, 5120,17,1,1, 2,1800,300,9200`
- 1800 は回転の分割数、2032 は高さ（127dpi で 406.4mm）と思われる

ScanParam の形（推測）：**ヘッダー 8 個＋面ごとのブロック 14 個（いずれも int32）**。
- ヘッダー [0] は cbSize、[7] は面の数（mode 0 は 1、mode 1 は 4）
- mode 1 の 4 面ブロックは、6 番目の値が 0, 450, 900, 1350 と並ぶ（0.1° 単位の面の角度？）
- mode 0 のブロック：`56,5,5,0,1,0,408,2,0,0,-1200,1800,2032,5120`
- mode 1 のブロック：`56,40,5,0,1,角度,408,2,-4600,0,-1200,4600,2032,5120`

ここから先：
- `ShowScanParamDialog` を開いて値を 1 つだけ変え、前後で ScanParam を比べて、各フィールドの意味を確定する
- 本番では Shift+Ctrl の抜け道は使わない。普通に InitPicza を呼んで、実機から機種を判別させる。人がいるときに

## MCP サーバーの形

- **A：MCP サーバーごと 32bit Python で動かす。** いちばん簡単。依存パッケージに 32bit 版があるかどうかは要確認
- **B：64bit の MCP サーバーから、32bit の小さな補助プロセスを呼ぶ**（標準入出力で JSON をやりとりする）。依存パッケージの心配がない

## 気をつけること

- DLL は MFC 製で、エラーのときに**メッセージボックスを出す**（例：「A,C軸モーターがBUSYです」）。画面のない環境で動かすと、ダイアログを閉じるまで止まるかもしれない
- `DoScanning` は同期で長くかかる。MCP からは別スレッドで呼んで、進み具合は別の方法で見る必要がある
- 進捗のコールバックらしきもの（スロット +0x68、関数ポインタ `[this+0x3c]`）がある。使い方は未解析
- 構造体（ScanModeInfo 152バイト、ScanParam）の中身はまだわからない。上の「ダイアログの前後で比べる」方法で割り出す
- 64bit の Python からは読み込めない（`OSError: [WinError 193]`）
