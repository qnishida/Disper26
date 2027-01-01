# 共通公開API

[English edition](../docs/public_api.md)

Python では、モデル作成から分散・感度・Hessian の計算まで、高水準 API（`disper26`）だけで完結する。
球面の弾性定数補間 GRID では、[Earth flattening transform（EFT）](#eft-policies)の影響を含めて界面深さに対する微分を求められる。
高水準 API の例では `import disper26 as d26` を使う。[練習例](../example_jp/README.md)を参照。

層や根を直接指定する場合は [`disper26.lowlevel`](lowlevel_api.md) と機能別の
`psv`、`sh`、`compliance` を使う。手法別の微分や細分化レベルごとの指定には
従来の拡張モジュール `disper26py` を使う。配布パッケージ `disper26py` を
インストールすると、すべての入口が利用できる。

高水準 API は C++ の `disper26::api`、C の `api_c.h`、Fortran の `disper26_api` と同じ C++ 実装を使う。
Fortran の低水準 API は [`disper26_lowlevel`](#fortran-lowlevel) を参照。

## モデル → 解 → 必要な計算

```python
import disper26 as d26

model = d26.create_model(
    [0.0, 10.0], kind="layer_cake",
    vs=[3.0, 4.5], vp=[5.2, 8.0], rho=[2.5, 3.3],
)
solution = d26.compute_dispersion(
    model, period=5.0, wave="Rayleigh", mode=0,
    outputs=("phase_velocity", "group_velocity", "hv_ratio"),
)
kernels = d26.compute_kernels(solution, basis="velocity_iso")
hessian = d26.compute_hessian(solution, basis="velocity_iso")
print(solution.phase_velocity, solution.group_velocity)
print([(p.entity, p.index, p.name, p.active) for p in kernels.parameters])
print(kernels.gradient, hessian.hessian.shape)
```

単位は km、s、g/cm³、GPa。入力周波数は通常APIでは周期 `period` に統一し、
基本モードは全言語で `mode=0` とする。周波数曲率の微分変数だけはフィールド名に
記載した角周波数 ω。重力加速度は km/s²。

モデルは入力をコピーする不変スナップショット。解はモデル、波種、周期、モード、
計算オプション、採用した根を保持する。後続の微分に `c_guess` や生の根配列を
渡し直す必要はない。プロパティ参照は計算を起動しない。

```python
grid = d26.create_model(
    [0.0, 10.0, 30.0], kind="grid", interpolation="stiffness",
    vs=[3.0, 3.4, 4.5], vp=[5.2, 6.0, 8.0], rho=[2.5, 2.8, 3.3],
)
curve = d26.compute_dispersion_curve(grid, periods=[8.0, 5.0, 8.0])
assert curve.phase_velocity[0] == curve.phase_velocity[2]
print(curve.periods)  # 入力の順番と重複を保持する
```

GRIDは `interpolation="stiffness"` または `"velocity"` が必須。同じノード値でも
補間する物理量が違えば異なるモデルであり、Hessianの都合で自動変換しない。
重複する二つの深度は不連続面の上下を表す。最深ノードの物性値が、その深さ以深の半無限媒質を定める。
補間・逆解析に使う深さの選び方は[弾性定数補間 GRID の深さ座標](#grid-depth-coordinates)を参照。

曲線は周期を内部で整列・重複除去して計算し、入力順に戻す。このGRIDを既定の細分化上限で
計算すると、例では `ConvergenceWarning` が出ることがある。各解の `diagnostics` で採用レベルと
推定誤差を確認できる。`mode` は各周期の
位相速度順の番号であり、固有関数によるモード同一性の追跡ではない。

[一様な海水層に流体 Cowling 重力を入れた場合](../docs/mode_counting.md#uniform-cowling-ocean)は、
海洋外部重力波も位相速度順に数える。水深 3 km、周期 100 秒の例では外部重力波が
`mode=0`、Rayleigh 基本モードが `mode=1` となる。
同じ Rayleigh 波を [Cowling 近似で直接計算](#direct-cowling-rayleigh-dispersion)するときは、
重力なしの根を基準に数えるため `reference_mode=0` を指定する。直接解の `diagnostics.mode_verified` は
重力加速度をゼロにしても偽のままである。

通常の分散計算で海水に重力を設定するには、例えば `K = 1.03 * 1.5**2` として
`water = d26.Material(1.03, K, K, K, 0., 0., gravity=0.00980665)` を使う。
`water` は `d26.create_layer_cake_model` の `layers` または `d26.create_grid_model` の
`materials` に含める。直接計算では重力なしの海水を用意し、計算時に重力加速度を渡す。
一様な海水層と等方固体からなる平面 GRID では、弾性定数補間と速度補間の両方で
海水層の重力を保持する。海底には同じ深さのノードを 2 つ設け、海水と固体を区別する。
海底の D/P と固体物性に対する感度は低水準 API の
実験的機能 [`disper26.lowlevel.compliance`](lowlevel_api.md#seabed-compliance) で求める。

### 数値計算のオプション

| オプション | 既定値 | 用途 |
|---|---|---|
| `max_steps` / `tolerance` | 5 / 1e-10 | GRID の分散・曲線（レベル 0 から `max_steps` まで）と周波数曲率の細分化 |
| `max_levels` / `derivative_tolerance` | 5 / 1e-6 | GRID 微分の細分化と誤差判定。[カーネルの要求量](#grid-kernel-levels)により適用範囲が異なる |
| `root_tolerance` | 1e-12 | 個々のメッシュでの根探索 |
| `num_sub_layers` | 10 | この設定を取る演算の層内分割数 |
| `backend` | `"dual"` | 変分 AD Hessian では `"vector"`、`"vector_dyn"` も選べる |
| `integration` | `"auto"` | 自動・解析・台形積分 |

Layer-cake Love 波の Hessian で `integration="trapezoidal"` を指定すると
`num_sub_layers` を使う。以前の台形積分結果を再現するには 200 を明示する。

### モード選択と追跡

分散計算では `Options.method` で追跡方式を選ぶ。既定は `standard`。
次の表は `verify`、`verify_mode`、`c_range`、`on_violation` を省略した場合を示す。

| method | mode count の使用 |
|---|---|
| `standard` / `mode_order` | 各周期・各使用レベルで番号を確認 |
| `continuation_recover` | 各レベルの初期探索と、局所追跡失敗時の復帰探索で番号を確認 |
| `continuation` | 初期探索・復帰も含め内部 count 0。近傍根を追跡 |

`continuation` では目的の根に近い `c_guess` を指定する。モード番号は未確認のままである。
`continuation_recover` は初期探索と復旧時に要求したモードを選ぶため、複数回カウントすることがある。
中間の周期や最終周期での定期的な確認は行わない。

確認方法を変更する場合は、次のどちらか一方を指定する。

- `verify_mode=True` は全点で根の番号を確認する。`continuation` と `continuation_recover` では
  `None` と `False` は表の動作を保つ。`standard` と `mode_order` は同じ探索を使い、
  `verify_mode=False` を拒否する。
- どの方式でも `verify` が既定の確認頻度に優先する。単一周期ではその点が端点になるため、
  `verify="endpoints"` で使用した全レベルを確認する。

実際に確認した根だけが `level_mode_verified=True` になる。

#### 次の周期の速度を予測する

`predictor="history"` は、同じレベルの直近最大 3 点とレベル間の情報を使う。
`predictor="auto"` は、同じレベルで計算済みの群速度を再利用する。
群速度を出力しない場合でも、次の周期の予測に使うため、追跡開始時に群速度を計算することがある。

解が欠損した場合や、海底での残差が許容値を超えて警告が出た場合は、次の周期から追跡をやり直す。
通常の群速度計算では、追跡を開始するたびに次の回数だけ自動微分（AD）を追加する。

- Layer-cake では 1 回追加する。
- 全周期で番号を確認する GRID ではレベル 0 で 1 回、それ以外の GRID ではレベル 0 と 1 で最大 2 回追加する。
- 単一周期の計算、次に異なる周期がない場合、周波数の相対変化が 25% を超える場合は追加しない。

流体重力を考慮したエネルギー積分で Rayleigh 波の群速度を求める場合は、
この計算を `predictor_ad_evaluations` に含めない。

番号を確認しない `"auto"` 追跡では、予測誤差に応じて局所探索の区間を決める。
レベル 2 以降では低水準 GRID 曲線と同じレベル間の適応探索も候補に加える。
レベル間の変化が直接 Brent 探索の条件を満たす場合はその探索を優先し、
それ以外は推定探索幅の狭い方を選ぶ。根とともに得た残差を再利用して重複計算を避ける。

#### 保存した根のモード番号を調べる

Python と C++ では `compute_mode_count(solution, level=-1)` を呼ぶ。
C の関数名は `d26_api_compute_mode_count`、Fortran は `compute_mode_count` である。
指定したレベルの外挿前の根と対応するメッシュについて、整数カウンタを 1 回だけ実行する。

- GRID では保存済みのレベル番号を指定する。`-1` は最後に生成したレベルを選ぶ。
- Layer-cake では `0` または `-1` を使う。保存されていないレベルを指定するとエラーになる。

細分化レベルも戻り値の整数モード番号も、全言語で 0 始まりである。
戻り値が要求番号と異なっても再探索は行わず、解の `mode` や診断の `mode_verified`、
`level_mode_verified` は変更しない。確認の対象は指定した周期とレベルに限られる。
根の位置では丸めでカウントがずれることがある。別のモードと判断する前に、
同じ層構造のメッシュを再現できる場合は [`disper26.lowlevel.compute_mode_count`](lowlevel_api.md#lowlevel-roots)
で根の両側のカウントを比較する。GRID を含め、高水準 API で番号を確認するには
`verify="every"` で解き直す。

```python
periods = [5.0, 5.2, 5.4]
curve = d26.compute_dispersion_curve(
    grid, periods=periods,
    options=d26.Options(method="continuation", c_guess=3.0))
longest_mode = d26.compute_mode_count(curve.solutions[-1])
shortest_coarse_mode = d26.compute_mode_count(curve.solutions[0], level=0)
```

曲線は既定で最長周期から最短周期へ内部計算するため、`c_guess` は最長周期の初期推定となる。
従来の計算方向を指定するには `Options(start="short")` を使う。
返却順は入力順なので、上の `[-1]` は入力の最後の地点を意味する。この例の二つのカウンタはともに `0` を返す。
カーネルや Hessian などの微分計算では、保存した根の番号を別途確認する。

#### Love 波の規格化を調べる

Love 波では Python と C++ の `compute_love_normalization_diagnostics(solution, level=-1)`
で、同じ保存根とメッシュについて振幅の規格化に伴うリスクを調べられる。
呼び出したときだけ層を走査し、根の再探索、残差評価、モードの計数は行わない。

| フィールド | 意味 |
| --- | --- |
| `level` | 調べた外挿前のメッシュのレベル |
| `max_exponent` | 連続する減衰区間ごとに $\nu h$ を合計した値の最大値 |
| `max_phase_exponent` | 下に伝播層がある減衰区間に限った最大値 |
| `phase_risk`, `derivative_risk` | 上部または内部の減衰区間を上向きに伝播させると、仮数部の有効桁の半分を失う可能性がある |
| `energy_risk` | 最下部の減衰区間も含め、片側からエネルギーを再構成する場合の同じリスク |
| `phase_path` | `upward` |
| `energy_path` | 有限層の一つでも解析的なモーメントの計算に両端を使う場合は `two_ended`、それ以外は `top_state` |
| `derivative_path` | 解析的な弱形式で用いる `matched_cap` または `scaled_upward` |

フラグは安定化前の誤差増幅の可能性を示す。指数を $x$、倍精度の機械イプシロンを
$\epsilon$ とすると、判定条件は $\epsilon\exp(2x)\geq\sqrt{\epsilon}$ である。
深部で大きく減衰すると、[安定化した積分](../docs/eigen_function.md#love-wave-reconstruction)
が正確でも `energy_risk` が立つことがある。フラグから誤差の大きさやモード番号は分からない。
各 `_path` はこのメッシュでの計算法を示す。別途実行した台形積分や直接伝播の自動微分の履歴は含まない。

#### 予測と復旧の履歴を読む

根の番号を確認するとき、`auto` はレベル 1 以降で同じ周期の粗いメッシュの根を使う。
レベル 0 では、位相速度だけを要求した場合も初回に群速度を求めることがある。
角周波数の相対変化が 25% 以内なら、`dc/dω=(c/ω)(1-c/U)` による一次予測を候補とする。
条件に応じて履歴や粗いメッシュの情報に切り替える。`predictor="group_velocity"` では
AD 評価を許可し、群速度 U を出力する場合はその評価を共用する。未要求の群速度は `None` となる。

局所追跡に失敗すると、既定の追跡設定の `continuation` は予測速度の ±20% 以内を探索し、
最も近い根を選ぶ。根がなければ Python では `disper26.Error`（`code="root_not_found"`）が発生する。
`continuation_recover` と全点確認の方式ではモード順探索に戻る。

どの方式でも `solution.mode` には要求した番号が残る。`continuation_recover` の通常の追跡点でも、
番号が未確認の場合がある。`diagnostics.mode_verified` は使用した全レベルで確認した場合だけ真となる。
一部のレベルだけを復旧した場合は `level_mode_verified` で個別の状態を調べる。
番号の確認と数値収束は独立している。`strict=True` でも確認頻度は変わらないが、
追加の残差判定に失敗すると指定した復旧方針に従って再探索することがある。

探索履歴は `solution.diagnostics` の `predictors`、`fallback_reasons`、`fallback_count`、
`mode_count_evaluations` で確認できる。`predictor_ad_evaluations` は `auto` の開始時と
明示的な群速度予測で行った AD 評価を数える。出力 U と共用した評価も含むが、出力専用の評価は含まない。

未確認の解から固有関数、エネルギー積分、重力補正、感度、Hessian、周波数曲率を求める前に、
保存済みの各レベルの根を再確認する。番号が一致しないと、Python と C++ では
コード `mode_mismatch` の例外が発生する。確認に成功した結果は内部で共有する。
元の解と診断は変更せず、確認状態を派生計算の結果に記録する。

これらの指定はPython/C++の型付き入口とFortranの `computation_options` で利用できる。
Cは既存の `d26_api_options` を維持し、追加の `d26_api_tracking_options` を
`d26_api_default_tracking_options` で初期化して `d26_api_compute_dispersion_ex` /
`d26_api_compute_dispersion_curve_ex` に渡す。拡張入口のcontextはNULLなら新規作業領域を使う。
`verify` / `on_violation` の空文字列と `verify_mode=-1` は未指定を表す。
低水準 `disper26py` の既存バッチの引数・既定方針は維持する。
共通APIと低水準バッチは数値カーネルを共有するが、探索制御は同じではない。
共通曲線は1回の呼び出し内でメッシュ・追跡状態を共有する。呼び出し間の作業領域再利用は
後述の `DispersionContext` を使う。

### 開始方向・初期速度範囲・確認頻度

| Options | 指定内容 | 省略時 |
|---|---|---|
| `start` | `"long"`: 最長周期から、`"short"`: 最短周期から | `"long"` |
| `c_range` | 開始点の位相速度範囲 `(lo, hi)` [km/s] | なし |
| `verify` | `"none"`: 通常の番号確認を省略、`"endpoints"`: 有効区間の開始・終了、`"every"`: 毎周期 | 上記のmethod別の動作 |
| `on_violation` | `"fallback"`: 指定番号を再探索、`"error"`: 例外、`"missing"`: 欠損値 | `verify` または `c_range` の指定時は `"fallback"` |

```python
options = d26.Options(
    start="long", c_range=(2.8, 4.2),
    verify="endpoints", on_violation="fallback")
curve = d26.compute_dispersion_curve(model, periods=[2., 5., 10., 20.], options=options)
```

この例は20→10→5→2秒で計算し、結果は指定した2・5・10・20秒の順に返す。
重複周期は一度だけ計算する。最初に解を得られる周期では、Layer-cake モデルでも
GRID の各生成レベルでも `c_range` が `c_guess` に優先する。高次モードが最長の要求周期に存在しない場合、
欠損周期を飛ばした最初の有効周期に範囲を適用する。
範囲の両端は有限・正で `lo < hi` が必要。探索範囲の上端は、半無限媒質のS波速度を用いて
Rayleigh波では $0.9995\,V_{SV}$、Love波では $0.9995\,V_{SH}$ に制限する。切り詰めた範囲が空なら入力エラーとする。
初期範囲のモードカウントから指定したモードが1つだけ含まれると確認でき、区間の両端で分散関数が有限な値をとって根を挟む場合は、
その区間で直接Brent法を使う。接する根や残差の問題には従来の狭い区間での探索を使う。

`verify` を指定すると、どの方式でもその確認頻度が優先される。`verify_mode` とは併用できない。
`verify` または `c_range` を指定した場合、追跡に異常があれば既定の `on_violation="fallback"`
が働き、モード数を調べて指定番号の根を探し直す。`on_violation="error"` では例外
`tracking_violation` が発生する。

`verify="none"` の開始時に `c_range` があれば、その範囲を走査する。範囲の指定がなければ
まず局所探索を試み、失敗した場合に限り、予測速度の ±20% と許容速度範囲が重なる部分を走査する。
どちらの走査でも検出した根が 1 つの場合に限り採用する。近接した根を見落とすことがあり、
番号は確認できない。`method="continuation"` で確認方法を指定せずに `c_range` を渡した場合も
同様に指定範囲を走査する。
`continuation` でモード数の計算を完全に省くには、`verify`、`verify_mode`、`c_range`、`on_violation` をすべて省略する。

`endpoints` は各有効区間の最初と最後の、外挿前の各レベル根を確認する。
終点で番号不一致を検出した自動復旧は、直前の確認済み地点から終点までを毎周期確認して
計算し直す。`missing` は同区間を欠損にする。途中で別モードへ移って元へ戻るケースは
両端確認では排除できないため、全周期の番号保証が必要な逆解析では `every` を指定する。

探索上限でのカウントから要求番号の不存在が分かった周期は、既定では `NaN` を返す。
`diagnostics.status="missing"`、`missing_reason="mode_not_found"` を記録し、他周期を続行する。
追跡異常を欠損にする指定では理由が `"tracking_violation"` となる。
要求した群速度・H/Vも欠損値となり、未要求量やLoveのH/Vは従来どおりNoneとなる。
欠損を予測履歴へ入れず、欠損区間を越える追跡は初期化し直す。
`strict=True` はこれらをエラーにする。入力不正や未対応条件は常にエラーとなる。
モード数や派生量を欠損解から求めると `missing_solution` となる。
感度や固有関数、エネルギー積分、重力補正などの派生計算では、
保存した根のモード番号が要求と異なる場合は `mode_mismatch` となる。

### モデル配列

GRID の正のノード間隔は 1e-12 km 以上とする。深さの等しい2ノードは不連続面を表す。

`create_model` は両モデルで深度と物性の配列を受け取る。`kind` は必須で自動判定しない。
LayerCakeの深度は層の上端で、物性は次の深度まで一定、最終点から下は半無限媒質となる。
深度は0から厳密に増加し、重複を許さない。厚さは深度差から生成する。
GRIDは0からの非減少深度列で、不連続面の重複は2点まで。最小点数はLayerCakeが1点
（均質半無限媒質）、GRIDが2点。LayerCakeに `interpolation` を指定するとエラーになる。
1点のLayerCakeでも `compute_dispersion(..., wave="Rayleigh", mode=0)` で
均質半無限媒質の基本Rayleighモードを計算できる。

物性の指定は `vs/vp/rho`、`vph/vpv/vsh/vsv/eta/rho`、`A/C/F/L/N/rho` の
いずれか完全な一組。全配列は深度と同じ長さの有限値の1次元配列とし、自動ソートや
スカラー展開はしない。等方性の流体は `vs=0`。物性の入力方式とGRIDの補間方式は独立。
入力から既存の不変モデルへ変換するため、モデル情報や微分軸の契約は変わらない。
LayerCakeのモデル情報は引き続き `thicknesses` と別の `halfspace` を保持する。
従来のオブジェクト入力は `create_layer_cake_model` / `create_grid_model` で利用できる。

VTI固体では、`vpv`（$V_{PV}$）と `vph`（$V_{PH}$）はそれぞれ鉛直方向と水平方向に伝播するP波の速度である。
水平に伝播するS波のうち、鉛直偏波の速度は `vsv`（$V_{SV}=\sqrt{c_{44}/\rho}$）、
水平偏波の速度は `vsh`（$V_{SH}=\sqrt{c_{66}/\rho}$）である。

正式なモデル種別は `layer_cake`。旧 `kind="pancake"` と `create_pancake_model`
も引数・既定値を維持した legacy 入口として使える。新名で作ったモデルの `kind` は
`"layer_cake"`、旧名で作ったモデルは `"pancake"` を返す。この表記は解、平坦化、
Q 補正後も保持され、C++・C・Fortran でも同じ規則を使う。計算処理は共通である。


## 結果と診断の契約

各周期の解 `ModeSolution` は次の順に確認する。

1. `diagnostics.status` が `"ok"` の場合も `diagnostics.messages` を読む。
   `"missing"` なら `diagnostics.missing_reason` を調べる。GRID の細分化が指定精度に届かないと
   `"warning"` になる。`solution.warning_reason` を調べると、[海底での残差に対する警告](#seabed-residual-warnings)と区別できる。
2. `diagnostics.availability["group_velocity"]` のように、量ごとに値の有無を確認する。
   `"computed"` は計算済みを示す。`"missing"` なら値は `NaN` になりうる。
   Python では `"not_requested"`（未要求）と `"not_applicable"`（適用外）の値は `None` になる。
3. `diagnostics.convergence_by_quantity` で量ごとの収束を調べる。
   `"not_converged"` は判定基準を満たさなかったことを示す。
   独立した誤差推定がない量では `"not_evaluated"` となることがある。
   Layer-cake の位相速度で `"converged"` が示すのは根探索の成功で、速度誤差の独立な推定値はない。
4. `diagnostics.mode_verified` で位相速度順のモード番号を確認できたかを別途調べる。
   `strict=True` でも、全周期で番号を確認するには `verify="every"` を指定する。

Python で引数の型が違う場合や未知のキーワードを指定した場合は `TypeError` が発生する。
配列の形状や値を Python 側で検査するときは `ValueError` が発生することがある。
共通 API のモデル検証や計算のエラーは `disper26.Error` の `code` で識別できる。

| 項目 | 契約 |
|---|---|
| 出力量 | `outputs` で指定。位相速度は解の必須量。既定でU/HVは計算しない |
| 未要求・適用外 | Python/C++では `None` / `std::optional`。LoveのHVは適用外 |
| 数値ゼロ | 計算されたゼロと、未計算・固定を区別する |
| 勾配 | `gradients["phase_velocity"]` 等。Pythonの `gradient` は位相速度勾配 |
| パラメータ軸 | `parameters` に `name, entity, index, unit, active` を保持 |
| 固定パラメータ | GRIDの流体ノードは `active=False`、微分はゼロ |
| Hessian | 位相速度の2階微分。Pythonは2次元配列、C++/Cは列優先配列と形状 |
| 診断 | `diagnostics` に計算法・収束状態・採用レベル・誤差推定・出力量の状態 |
| 所有権 | Python配列はコピー。Cハンドルは参照カウント、Fortranは代入・終了処理で管理 |

既定では外挿が指定精度に届かなくても結果と診断を返す。Pythonは
`ConvergenceWarning` を発行する。`Options(strict=True)` では、要求した量が欠損、
未収束、または一部の Hessian のように `convergence="not_evaluated"` の場合に例外が発生する。
Layer-cake の位相速度で strict の判定に合格した場合、確認できたのは根探索の成功と
適用対象の残差条件である。速度誤差の独立した推定はない。

`compute_dispersion` の解と `compute_dispersion_curve` の各周期の解では、
`relative_error` は位相速度の外挿誤差を推定する。
`convergence_by_quantity` で量別の状態を確認できる。Layer-cake でも GRID でも、
U または Rayleigh の H/V を要求した場合は、
位相速度が収束していても全体の `diagnostics.convergence` は `"not_evaluated"` となり、
strict では `disper26.Error`（`code="not_converged"`）が発生する。

派生計算のOptionsは各呼び出しの設定であり、解のOptionsを暗黙に継承しない。
根の追跡には解に保存したモード・root toleranceを使い、必要な追加レベルのみ生成する。

<a id="seabed-residual-warnings"></a>

### 海底での残差に対する警告

一様な海水層を含むモデルで重力を無視して Rayleigh 波を計算するときは、
[海底での残差](../docs/fluid_layers.md#matching-a-uniform-acoustic-ocean-at-the-seabed)を使って、
海水と固体の境界条件がどの程度満たされているかを確認する。
固体側の水平変位は、残差の正規化にだけ重み 0.6 で用いる。境界条件自体は変わらない。
残差の値（ppm）から速度誤差は推定できない。海底の鉛直変位がゼロに近いときは、
分枝を確認できても、丸めた根だけで再計算したモード数が一つ大きくなったり、
H/V の大きさや符号が不確かになったりする。海面の鉛直変位を 1 に規格化した
固有関数では固体側の振幅が非常に大きくなることがある。節の近くでは
`status="ok"` でも、振幅やその感度の精度は別途確認する。

各メッシュの通常の根に対する重み付き残差の判定基準は、`strict=False` でも 0.1 ppm である。
`Options(strict=True)` では、鉛直変位と法線応力だけで規格化した残差も各メッシュで確認する。
両方の残差が有限で絶対値が 0.1 ppm 以下の根だけを、次の予測や GRID の外挿に使う。

strict モードでの再探索と例外は、探索の段階によって異なる。

- **モード確認済みの初期探索**では、`c_range` が要求モードだけを含むと確認できれば、
  どちらの残差で不合格になっても `on_violation` の設定によらずモード順に一度だけ再探索する。
  GRID で周期の履歴がないレベルを粗いメッシュの根から初期化し、候補のモード番号を確認できた場合も同様である。
- **周期の履歴があるレベルでの予測やモード未確認の初期区間**では、復旧する設定なら一度だけ再探索し、新しい根を再判定する。
  `on_violation="error"` または `"missing"` の場合は、Python で `disper26.Error`（`code="tracking_violation"`）が発生する。
- **最終的な残差判定**に失敗すると、例外コードは `not_converged` となる。
- **既定のモード未確認の継続探索**はモード数を使わない。候補が見つからない場合は残差判定の前に
  `disper26.Error`（`code="root_not_found"`）が発生する。

重力なしの一様海水層と弾性固体からなる層モデルでは、高速度層の下に閉じ込められた
Rayleigh 波の海底での振幅が極めて小さく、速度の丸めだけで重み付き残差が大きくなることがある。
高水準 API ではモード数を使った探索で残差基準を満たせなかった場合に限り、
分散関数の符号とモード数の変化を根の両側で再確認する。モード未確認の探索、
低水準の走査、GRID、直接 Cowling では、この警告付きの回復処理は行わない。

| 結果 | 意味 |
| --- | --- |
| `diagnostics.status == "warning"` かつ `solution.warning_reason == "bed_residual_exceeded"` | モード数が指定番号から次の番号に変わる区間を確認した。`mode_verified` は真だが、位相速度は `convergence="not_converged"`。Python は `ConvergenceWarning` を発行する。 |
| `diagnostics.missing_reason == "bed_interval_unverified"` | 指定モードを分離できず、要求した値は NaN。探索範囲外の `mode_not_found` と区別する。 |
| `Options(strict=True)` | モード数を使って探索した結果、海底での残差が判定基準を満たさない場合は、警告付きの回復処理を行わず、例外 `disper26.Error`（`code="not_converged"`）が発生する。 |

この警告が出たときは、`compute_mode_count(solution)` で指定番号を再確認できるように
区間下端の速度を保存する。この速度を使って海底での重み付き残差を計算し、その絶対値（ppm）を
`solution.bed_residual_ppm` に記録する。
`solution.root_bracket_width` は球面補正前の平面モデルでの区間幅（km/s）である。
幅の上限は `root_tolerance` と $10^{-12}$ km/s のうち小さい方。この区間が挟むのは数値計算した分散関数の符号変化であり、
関数の評価自体に伴う丸め誤差は含まない。区間幅や残差から速度誤差の上限は求められない。この警告がない解では理由は空文字、両数値は NaN。
C の `d26_api_solution_info`、Fortran の `%info` でも同名のキーを使う。

群速度を要求した場合、区間両端で自動微分から得た符号付き群速度の差が、
絶対値の大きい方の $10^{-9}$ 倍と倍精度機械イプシロンの 64 倍（km/s）の和以下なら
値を返す。この判定は安定性の確認に限る。不安定な群速度と要求された H/V は NaN となり、
`diagnostics.availability` の該当する項目は `"missing"` になる。
Python では未要求の群速度や H/V は `None` で、状態は `"not_requested"` となる。
固有関数、エネルギー積分、感度、Hessian、周波数曲率、重力補正を計算すると
Python では `disper26.Error`（`code="bed_residual_exceeded"`）が発生する。分散曲線ではこの点で追跡を区切り、
警告付きの速度を次の周期の予測に使わない。

### 符号付きRayleigh楕円率

`hv_ratio` は符号付きの比 ε = y3/y1 で、`d_HV` と `hv_ratio` の勾配はその微分である。
従来の振幅比から意味が変わった。C・Fortranと旧名を含め、同じ規約を使う。
zを上向き、波の位相を exp(i(kx−ωt)) とすると、固有関数配列 `uz` と `ur` は
それぞれ y1 と y3 を格納し、水平変位の複素振幅は i·y3 である。
波が正の x 方向に伝播するとき、ε > 0 は媒質粒子の楕円運動が prograde、ε < 0 は retrograde であることを示す。
粒子が楕円の最上点を通る瞬間の水平速度は、prograde では波の進行方向、retrograde ではその反対を向く。

Layer-cakeとGRIDでは、固体自由表面、または海底の固体側で評価する。
せん断応力ゼロの条件から、$Y_{14}\ne 0$ のとき、固体側の小行列式を用いて $\epsilon=-Y_{12}/Y_{14}$ と表せる。
従来の海底振幅には自由表面の法線応力条件が使われていた。
GRIDでは値と勾配を符号付きで外挿する。一定物性の区間を一様に摂動した場合の層感度は、
その区間の両端ノードの感度を足して比較できる。

振幅比 E = |ε| の微分は、ε ≠ 0 では sign(ε)·dε/dp である。
水平変位がゼロを横切るときは |ε + 勾配 · Δp| から振幅を予測できる。
滑らかなゼロ交差では符号付き比を微分できるが、振幅の微分と正規化感度
(p/ε)·dε/dp は特異になる。鉛直変位がゼロの点は比の極で、値と感度は未定義である。共通APIで要求した分散値が非有限なら `numerical_failure` になる。

Love 波の H/V は未定義であり、要求していない値には既存の出力規約が適用される。

## 微分の座標系と対応範囲

`basis` は明示指定する。モデルの補間方式とは独立である。

| basis | 各層・ノードの軸順 |
|---|---|
| `stiffness_vti` | A, C, F, L, N, Rho |
| `stiffness_iso` | Lambda, Mu, Rho |
| `velocity_iso` | Vs, Vp, Rho（等方モデルに限定） |
| `velocity_vti` | rho, vph, vpv, vsh, vsv, eta |
| `log_velocity_vti` | 上記6量の自然対数。微分対象のパラメータ（`active=True`）は対数を取る前の値が正であること。 |

両方の `_iso` 基底は等方な基準媒質に対して等方性を保つ摂動を扱う。
`stiffness_iso` の独立な弾性定数はラメ定数 $\lambda$ と $\mu$（GPa）である。密度微分では $\lambda$ と $\mu$ を固定し、
`velocity_iso` の密度微分では Vs と Vp を固定する。同じ等方解に対し、
`compute_kernels(solution, basis="velocity_iso")` は Vs と Vp を、
`basis="velocity_vti"` は $V_{PH}$、$V_{PV}$、$V_{SH}$、$V_{SV}$ を独立に摂動する。
`isotropic` と `stiffness` もそれぞれ `velocity_iso` と `stiffness_vti` の別名として使える。
結果の基底名には指定時の表記を返す。

A = 2L で VTI 速度座標を選ぶには、eta を含む VTI 速度配列を与える。
等方速度配列では eta = 1 である。この点では弾性定数だけから eta を復元できない。
速度補間 GRID の個々の VTI 弾性定数に対する感度には、速度への逆変換が一意に定まることが必要である。

半無限媒質は `entity="halfspace"` で区別する。速度・対数座標のHessianには
`Jᵀ H J` に加え、物性写像の2階微分と勾配の項も含める。
`compute_hessian_reduced(solution, projection)` は縮約パラメータの摂動を弾性定数・密度の摂動に変換する**線形**写像を受け取る。
非線形写像の曲率項はこの関数の対象外。フルHessianを生成する代替処理は行わない。

GRID の物性 Hessian を繰り返し計算するときは、`Options(backend="vector")` で
一度に最大 16 方向を微分できる。既定は `"dual"`。モデル間やレベル間の比較では
同じバックエンドを使う。

<a id="grid-kernel-levels"></a>

### GRID カーネルの細分化レベル

全層が固体の GRID で `compute_kernels` が使う計算法は、`outputs` と補間方法で決まる。
次の表は `method="standard"` で H/V を省略した場合を示す。
分散解の採用範囲はレベル 0 から `solution.diagnostics.accepted_level` まで。

| 要求する勾配 | 補間方法 | 使用するレベル | 誤差推定 |
|---|---|---|---|
| 位相速度のみ | 弾性定数 | `max_levels` まで。必要なら根を追加計算 | 外挿前の隣接レベルの勾配差 |
| 位相速度のみ | 速度 | 分散解の採用範囲 | 連続する外挿後の勾配差 |
| 位相速度と群速度 | 両方 | 分散解の採用範囲 | 各勾配について同じ外挿後の比較 |
| 群速度のみ | 両方 | 分散解の採用範囲 | `not_evaluated` |

弾性定数補間で位相速度だけを要求すると、相対変化が `derivative_tolerance` を下回るか
増加に転じた時点で細分化を止める。Rayleigh の位相速度勾配の層内積分には、
単独要求で台形積分、群速度との同時要求で解析積分を使う。このため群速度を追加すると、
粗いメッシュでは位相速度勾配の値が変わることがあり、細かいメッシュでも収束判定が異なる場合がある。
この位相単独経路で `max_levels=0` を指定すると、`relative_error` は初期値の 1.0 のままになる。
このため許容値が 1.0 以上だとレベル間の比較をせずに strict 判定を通る場合がある。

分散解の採用範囲を使う計算では、`max_levels` で範囲を延長・短縮しない。
以前の呼び出しで保存した追加レベルも使わない。`derivative_tolerance` は計算後の判定に使う。
基底変換前の補間座標で各勾配を比較し、相対変化の最大値を `relative_error` に返す。
各量の判定は `convergence_by_quantity` で確認できる。

選択した経路は `diagnostics.method` に記録される。Rayleigh の同時要求と速度補間の位相単独要求では、
いずれかのメッシュで次の条件の一方でも成り立つと、全レベルで従来の AD 経路を使う。

- `Vsv >= c` の層の下に `Vsv < c` の層がある。
- S 波の波長と水平波長の短い方の半分、すなわち `0.5 * period * min(Vsv, c)` を超える厚さの層がある。

ここで `Vsv = sqrt(L / rho)`、`c` はそのメッシュでの位相速度を表す。
flat の界面 Hessian 行にも同じ判定を適用する。元のメッシュを保つため、
粗い層分割に起因する誤差は残る。物性勾配は `method="ad"` で伝播の AD を明示的に選べる。

許容値を満たさない場合は `not_converged` となり、Python は `ConvergenceWarning` を発行する。
分散解の採用範囲を使う計算で 1 レベルしかない場合や AD に切り替えた場合は、
`not_evaluated` となり収束警告は出ない。`strict=True` ではどちらも
コード `not_converged` の `Error` となる。群速度勾配の値が同じでも、
単独要求では誤差推定が得られず、同時要求では strict で成功する場合がある。

### 対応する演算

| 操作 | 対応 |
|---|---|
| 分散、曲線、カーネル | Layer-cake、弾性定数補間 GRID、速度補間 GRID |
| 物性のフルHessian | Layer-cake、弾性定数補間 GRID |
| 物性の縮約Hessian | 弾性定数補間 GRID |
| `compute_interface_kernels` | 全層が固体の Layer-cake または弾性定数補間 GRID（flat・球面） |
| `compute_interface_hessian_row` | 全層が固体の弾性定数補間 GRID（flat・球面） |
| `compute_eigenfunctions`、`compute_energy_integrals`、`compute_frequency_curvature` | 解を保持する各モデル。GRIDの波動場と積分は採用メッシュ上の量 |
| `compute_gravity_phase_correction` | 重力なしの平面 Layer-cake モデルの Rayleigh 波。半無限層を含む解析的な位相速度補正。C++ と Python で利用できる。 |
| `compute_gravity_correction` | 同じ基準モデルに対する数値積分による位相速度と群速度の補正。4 言語に対応。 |
| [`compute_dispersion_cowling_rayleigh`](#cowling-近似による-rayleigh-波の直接計算) | 陸域または一様な海洋下の平面 Layer-cake モデルで位相速度と符号付き群速度を直接計算。C++ と Python に対応。 |

弾性定数補間 GRID で界面を動かすときは、同じ深さにある上下のノードを一緒に動かし、各ノードの**入力座標系での物性値**を固定する。
`compute_interface_kernels` は各界面の深さに対する位相速度勾配を返す。`compute_interface_hessian_row` の各列は、指定した基底のノード物性、続いて全界面の深さに対応する。
既定手法は flat では勾配が `variational`、Hessian 行が `variational_ad`、球面ではどちらも `ad` である。
順計算・微分・結果表示で使う深さの選び方は[弾性定数補間 GRID の深さ座標](#grid-depth-coordinates)を参照。

Rayleighの固体半無限媒質の上に表面流体層が連続する場合、`compute_energy_integrals` の `integration="auto"` は解析積分を選ぶ。低水準の点列版 `compute_energy_integrals_analytical_rayleigh` は固体専用である。

GRIDの周波数曲率は固有のRomberg停止条件を使うため、戻り値の位相速度が元の
解と異なる場合がある。固有関数・積分の採用メッシュ上の値とは区別する。

流体を含むLoveのモード探索は対象外。実際のモデルについて
`get_capabilities(model, wave=...)` が対応可否と理由を返す。未対応の手法は `unsupported`、基底の不整合や変換の二重適用は `invalid_argument` となる。CとFortranはステータスコードで通知する。
一般の物性・界面微分には重力を無視した基準モデル（$g=0$）を使う。
[低水準のコンプライアンスモジュール](lowlevel_api.md#seabed-compliance)では、
固定した海水層に流体 Cowling 重力を入れた外部重力波についても固体物性の感度を計算できる。

標準経路は `Options(method="standard")`。明示的な `ad`、`variational`、
`variational_ad` の可否は演算ごとに異なる。GRIDの固定レベルFull ADなどの
検算専用機能は従来の低水準APIで利用する。

## 変換とPREM

<a id="eft-policies"></a>

### Earth flattening transform（EFT）の設定

`Geometry()` の既定は従来どおり平面である。球面の `Geometry("spherical_ba97")` には
[Disper26 論文の 2.3 節と 7.1 節](https://arxiv.org/abs/2612.05744)で採用した波種別の指数を用いる。
長周期の波が感度を持つ深部ほど、密度の変換方法によるインピーダンスの差が大きくなる。
以前の共通指数では長周期 Rayleigh 波の位相速度が系統的に低くなることがある。
この変更は群速度、感度、Hessian、逆解析結果にも影響しうる。

球面深さを $d$、半径を $r=R-d$、半径比を $x=r/R$ とする。
API での平坦化深さは下向き正の $z_f=R\ln(R/r)$ で、式 (10) の鉛直座標とは符号が逆である。
式 (11) に従い、固体の弾性定数 $M=A,C,F,L,N$ は $M_f=x^p M_s$、
密度は $\rho_f=x^q\rho_s$、$q=p+2$ と変換する。速度の倍率は $1/x$ になる。
次の 3 設定では `flattening_exponent` は $e=-p$ を表し、$q=2-e$ となる。
**ゼロを含む有限値**を明示するとどちらの波種でもその値を優先する。
流体は密度を保存し、$C_f=x^{-2}C_s$ とする。

固体の密度を変換する際、`spherical_cps` では Computer Programs in Seismology（CPS）と同じ指数を使う。

| Geometry | Rayleigh 波 $(p,q,e)$ | Love 波 $(p,q,e)$ |
|---|---|---|
| `spherical_ba97` | 0, 2, 0 | 3, 5, −3 |
| `spherical_cps` | 0.275, 2.275, −0.275 | 3, 5, −3 |
| `spherical_ba97_legacy` | 2, 4, −2 | 2, 4, −2 |

旧 BA97 の既定値は `spherical_ba97_legacy` または `flattening_exponent=-2.0` で再現できる。
従来の `spherical_experimental_density` は指定値を直接 $q$ と解釈し、流体を含め従来の変換を維持する。

Love 波と Rayleigh 波のどちらを計算するときも、`compute_dispersion` や
`compute_dispersion_curve` に同じ球面モデルを渡せる。
入力の `model.eft` は指定した設定を保持し、波種に依存する未確定の指数は NaN となる。
解の `solution.eft` で適用した設定、波種、半径、$e,p,q$、明示指定の有無 `explicit_exponent`、
入力の明示的平坦化の有無 `flattened`、速度補正の有無 `cps_corrected` と係数 `correction_factor` を確認できる。

明示的変換は `earth_flattening_transformation(model, wave="Love")` と書く。
指数が波種に依存する設定で、波種も固定指数も省略するとエラーになる。
固定指数を指定した場合や Legacy を選んだ場合は、波種を省略して変換したモデルを Love 波と Rayleigh 波の両方に使える。
波種を指定して変換したモデルは、その波種にだけ使える。変換済みのモデルに再度 EFT を適用するとエラーになる。

### CPS の追加速度補正

`spherical_cps` では [CPS の固体の密度指数](https://www.eas.slu.edu/eqc/eqc_cps/TUTORIAL/SPHERICITY/)
を使う（[Biswas, 1972](https://doi.org/10.1007/BF00875629) も参照）。
どの設定でも、既定の位相速度は平面の分散方程式の根から求める。
CPS の設定を使った解または分散曲線には、速度補正を明示的に一度だけ適用できる。元の解は変化しない。

```python
import disper26 as d26

earth = d26.load_prem_spherical(geometry=d26.Geometry("spherical_cps"))
solution = d26.compute_dispersion(
    earth, period=100., wave="Rayleigh", outputs=("phase_velocity", "group_velocity")
)
corrected = d26.apply_cps_spherical_correction(solution)
print(solution.eft.q, solution.phase_velocity, corrected.phase_velocity)
print(corrected.eft.correction_factor, corrected.group_velocity)
kernels = d26.compute_kernels(corrected, basis="stiffness", options=d26.Options(max_levels=8))
```

[CPS 3.30 の配布ソース](https://rbherrmann.github.io/ComputerProgramsSeismology/NP330.Oct-12-2026.tgz)の
`sdisp96.f`（`sphere`）が密度を変換する。速度補正は `sregn96.f`（`sprayl`）で
Rayleigh 波に $\alpha=0.5$、`slegn96.f`（`splove`）で Love 波に $\alpha=1.5$ を使う。
互換性の範囲は固体の指数と選択式の速度補正である。CPS では流体密度の扱いが異なり、
半無限媒質を一時的に厚さ 1 km の層として扱うため、数値に差が生じうる。

角周波数 $\omega$ と半径 $R$ を固定した場合の速度と、物性・界面深さに関する微分は次式で与えられる。

$$
b=\left(\frac{\alpha}{\omega R}\right)^2,\quad F=\sqrt{1+bc_f^2},\qquad
c_s=c_f/F,\qquad U_s=F U_f.
$$

$$
\begin{aligned}
g_{c_s}&=F^{-3}g_{c_f},\\
g_{U_s}&=F g_{U_f}+(b c_f U_f/F)g_{c_f},\\
H_{c_s}&=F^{-3}H_{c_f}-3 b c_f F^{-5}g_{c_f}g_{c_f}^{\mathsf T}.
\end{aligned}
$$

位相速度の式はフル・縮約 Hessian と GRID の界面 Hessian 行にも適用する。
周波数微分には $k_s^2=k_f^2+(\alpha/R)^2$ を使う。根の初期値、モード追跡・計数、固有関数、
H/V、エネルギー積分 $I_1,I_2,I_3$、収束診断は平面系に保つ。
エネルギー積分と周波数曲率の API が返す速度には、それぞれの計算で使った根に対応する補正を施す。
重力補正は対応する未補正の解から別途求める。低水準 API と逆解析は平面系の根を使う。

<a id="grid-depth-coordinates"></a>

### 弾性定数補間 GRID の深さ座標を選ぶ

**どの深さで弾性定数と密度を区分線形と仮定し、どの深さで界面を動かすか**で選ぶ。$d$ は地表から測った球面深さ、$z$ は平坦化深さで、どちらも km、下向き正とする。$R$ は地球（または対象天体）の半径である。

| 目的 | モデルの渡し方 | 順計算・逆解析で使う座標 |
|---|---|---|
| Flat で閉じる | Flat のノードをそのまま渡す。`Geometry("flat")` が既定 | 弾性定数と密度は $z$ で区分線形。界面勾配は $\partial c/\partial z$ |
| 球面で閉じる（内部で EFT） | 球面ノードを `Geometry("spherical_ba97")` などの[球面設定](#eft-policies)で渡す | 弾性定数と密度は $d$ で区分線形。MCMC の提案、界面勾配 $\partial c/\partial d$、Hessian を球面のモデル変数で扱う |
| Flat で計算し、入出力を球面で扱う | 球面の参照ノードを最初に一度だけ `earth_flattening_transformation` で変換し、返された Flat モデルを使う | 1 行目と同じく、提案・勾配・Hessian は Flat 座標。推定したノードや各事後サンプルを、表示時に球面座標へ戻す |

たとえば「球面でのノード物性を固定し、不連続面を実深さで 1 km 下げたときの位相速度」を求めるなら、球面モデルをそのまま渡す。
ソルバーは各ノード間を $z$ で等分し、小層の中点を $d$ に戻す。その深さで弾性定数と密度を補間し、その半径で EFT を適用する。半無限媒質は上端の半径を使う。

界面を動かすと小層厚、補間位置、物性の変換係数が変わる。界面の勾配と Hessian 行を要求すると、各細分化レベルでこれらの変化と分散方程式の根を自動微分し、外挿する。
サロゲートを使わず MCMC で位相速度だけを求める場合は、各提案で順計算の EFT を行う。界面微分の計算は生じない。

同じ球面ノードから、球面深さと平坦化深さに対する勾配をそれぞれ求める例を示す（重力を無視した全層固体モデル）。

```python
import disper26 as d26

spherical = d26.create_grid_model(
    [0., 18., 18., 55.], vs=[3., 3.55, 4.04, 4.55],
    vp=[5.4, 6.3, 7.2, 8.22], rho=[2.55, 2.75, 3.05, 3.35],
    interpolation="stiffness", geometry=d26.Geometry("spherical_ba97"),
)
flat = d26.earth_flattening_transformation(spherical, wave="Rayleigh")
for model in (spherical, flat):
    solution = d26.compute_dispersion(model, period=26., options=d26.Options(max_steps=8))
    gradient = d26.compute_interface_kernels(solution)
    row = d26.compute_interface_hessian_row(solution, interface_index=0, basis="stiffness_vti")
    print(model.geometry.kind, solution.phase_velocity, gradient.gradient[0], row.hessian[0, -1])
```

出力の最終列は、それぞれ $\partial^2 c/\partial d^2$ と $\partial^2 c/\partial z^2$ である。2 列目の位相速度は、球面モデルで 3.872741 km/s、先に平坦化したモデルで 3.872796 km/s となる。後者は変換済みのノード間を $z$ で線形補間する。$z=R\log(R/(R-d))$ は $d$ に対して非線形で、物性の変換係数も半径に依存するため、両モデルでは一般にノード間の物性分布が異なる。

**結果表示だけなら**、推定深さを $d=R(1-e^{-z/R})$ で戻す。ノード物性も表示する場合は、その推定半径 $R-d$ で元と同じ EFT の係数を使い、物性の変換を逆にたどる。位相速度 $c$ は順計算の値をそのまま使う。
`earth_flattening_transformation` は球面から Flat への変換で、返されたモデルには変換履歴が残り、二重変換を拒否する。

**Flat モデルの Taylor 展開を球面変数で書き直す場合**は、深さと物性を合わせたノード変換 $y=T(x)$（球面 $x$、Flat $y$）が必要になる。
$J=\partial y/\partial x$ とすると、$g_x=J^\top g_y$、$H_x=J^\top H_yJ+\sum_i (g_y)_i\nabla_x^2 T_i$ である。
この連鎖律で得られるのは、先に平坦化したモデルの微分である。球面深さで線形補間するモデルのサロゲートには、球面モデルから直接得た勾配と Hessian を使う。

### Layer-cake・減衰補正・PREM

球面 Layer-cake を直接渡すと、各層を平面の 1 層に変換して解く。界面深さを平坦化し、有限層の物性は
球面深さの中点、半無限媒質は上端で変換する。この近似では層の細分化や Romberg 外挿を行わない。
明示的に平坦化した場合と速度は同じになる。球面入力では物性感度と Hessian は元の物性に対する微分を返す。
界面勾配は平坦化深さ、隣接する層の中点、最深界面では半無限媒質上端の半径の変化も含む。
明示的に平坦化したモデルの微分は平面座標で返す。界面 Hessian 行は従来どおり弾性定数補間 GRID が対象である。

Q 補正は媒質の非弾性による物理分散を表し、座標と物性を写す EFT とは独立である。
球面モデルを直接解く場合は元の球面モデルに対象周期の Q 補正を適用してから解く。

`apply_mineos_physical_dispersion` は半無限媒質を含むQ配列を受け取り、補正周期と
基準周期を保存する。LayerCakeでは層数+1、GRIDではノード数。補正済みモデルの
再補正・別周期での利用を拒否する。周期列を計算するときは元モデルから各周期用の
モデルを作る。

同梱 PREM を使う場合、`load_prem_spherical` は内部で EFT を行うための球面ノードを、`load_prem_flat` は一度平坦化した Flat 計算用のノードを返す。
いずれも Python 専用で、上部地殻を地表まで延長する。キーワード専用引数 `max_depth_km=500.0`、
`max_spacing_km=10.0` で深さと間隔を指定する。球面の既定値は論文方式で、
平坦化する場合は `load_prem_flat(wave="Rayleigh")` のように指定する。
別の球面設定を選ぶには半径 6371 km の `geometry=` を指定する。
**旧 PREM ローダー**は `density_exponent=-2.275` で再現する。これは直接指定する $q$ で、
Legacy BA97 や CPS の指数と異なる。両引数は併用できない。同梱PREMでは深さ2,891 kmまで指定でき、
境界上ではマントル側の物性を半無限媒質に使う。それより深い指定では `ValueError` が発生する。

逆解析の PREM ローダーでは `geometry=` に相当する指定が `refinement_policy=GridRefinementPolicy("spherical_cps")` となる。
Love 波と Rayleigh 波の同時逆解析には球面ノードを用いる。検証用の `shallow_reference` は従来の $q=-2.275$ を維持する。
EFT を変更したときは球面モデルの逆解析キャッシュを再生成する。

### 重力補正

重力なしの平面 Layer-cake モデルで求めた Rayleigh 波の解を基準にする。
どちらの補正にも CPS 速度補正後の解は使えない。
`delta_c = c(g) − c(0)`、群速度も補正するときは `delta_u = U(g) − U(0)` を一次摂動で近似する。
予測値を求めるときは基準値に足し、観測値を基準モデルと比較するときは観測値から引く。
両関数とも、指定領域で下向きの重力加速度を一定とする。`gravity` は有限の非負値で、
既定値は `9.80665e-3` km/s²。`region` は `"solid"`（既定）、`"fluid"`、`"all"` から選ぶ。

#### 位相速度の解析的補正

C++ と Python の `compute_gravity_phase_correction` は `GravityPhaseCorrection` を返す。
保存したモードの根をその周波数で使い、基準解に群速度があれば再利用する。
なければ同じ根で自動微分（AD）により求める。`phase_velocity` と `group_velocity` は
補正前の速度（km/s）で、補正量は `delta_c` のみ。元の解は変更しない。

```python
import numpy as np
import disper26 as d26

water = d26.create_fluid_parameters(1.5, 1.03)
crust = d26.create_isotropic_parameters(3.2, 5.8, 2.7)
mantle = d26.create_isotropic_parameters(4.5, 8.0, 3.3)
model = d26.create_layer_cake_model([water, crust], [3.0, 20.0], mantle)
ref = d26.compute_dispersion(model, period=100.0)
kg = d26.compute_gravity_phase_correction(ref, region="all")
c_uniform = kg.phase_velocity + kg.delta_c

g_layers = np.array([0.00980, 0.00981])
g_halfspace = 0.00990
delta_profile = (np.dot(kg.layer_coefficients, g_layers)
                 + kg.halfspace_coefficient * g_halfspace)
c_profile = kg.phase_velocity + delta_profile
```

C++ では `disper26::api::compute_gravity_phase_correction(ref, 9.80665e-3, "all")` と呼び出す。
結果には指定した `gravity` と `region` が残る。どちらを変えても係数（単位は秒）は同じで、
モデル、モード、周波数を固定したまま再利用できる。

| フィールド | 積分範囲 |
|---|---|
| `layer_coefficients` | 入力した有限層ごとに上から順に 1 個。Python では NumPy 配列のコピー |
| `fluid_coefficient` | 流体層の合計。流体がなければゼロ |
| `solid_layers_coefficient` | 有限の固体層の合計 |
| `halfspace_coefficient` | 半無限層の上端から無限深までの減衰成分 |
| `solid_coefficient` | 有限の固体層と半無限層の合計。`"solid"` に対応 |
| `total_coefficient` | 流体層と全固体層の合計。`"all"` に対応 |

例では、有限層ごとに異なる重力加速度を与え、半無限層にも 1 つの値を指定した。
各係数は深さ方向に積分済みなので、層厚を再度掛ける必要はない。
あらかじめ EFT を適用したモデルを使う場合は、平面座標での重力加速度を指定する。
重力加速度の変換は行わない。球面モデル、GRID、CPS 球面補正を適用済みの解は対象外である。

C++ と Python の `get_capabilities` では `gravity_phase_correction` の手法を `analytical` と表示する。
[エネルギー積分との整合性検査](../docs/energy_integral.md#analytical-phase-sensitivity)では、
保存した根でエネルギー積分から求めた群速度と基準解の群速度を比較する。
モードが確認できても、極端に遅い堆積層がある場合や保存した根の精度が低い場合に検査に失敗することがある。
このときは他の手法に切り替えず、Python では `disper26.Error`（`code="numerical_failure"`）が発生する。
`root_tolerance` を緩めていた場合は、値を小さくして基準解を求め直してから再試行する。

検査に合格しても、個々の有限層や半無限層の係数の相対精度は保証されない。
結果は `convergence="not_evaluated"` で、一次近似の誤差は評価しない。自己重力は対象外である。

#### 数値積分による位相速度と群速度の補正

`compute_gravity_correction` の既定値は層内分割数 `num_sub_layers=40`、角周波数の相対差分幅
`domega_relative=0.005` である。`Options.num_sub_layers` とは独立に関数に渡す。
既定値を使う場合も、対象モデルで両方の値を変えて収束を確認する。結果は元の解を
変更せず、補正前の速度と `delta_c` / `delta_u` を別フィールドで返す。
[重力カーネルの数値積分](../docs/energy_integral.md#rayleigh-gravity-post-correction)は半無限層の上端までである。
`region="solid"` または `"all"` のときは、半無限層と同じ物性の有限層を加え、対象周期帯で
`delta_c` と `delta_u` の両方が収束する深さを確認する。

<a id="direct-cowling-rayleigh-dispersion"></a>

### Cowling 近似による Rayleigh 波の直接計算

C++ と Python では、指定した領域に背景重力を入れた分散方程式を 1 周期ずつ解き、位相速度と
群速度を同時に求められる。通常の分散解に[一次の重力補正](#重力補正)を加える方法も
引き続き使える。直接計算で得た速度に重力補正を重ねて加えないこと。

```cpp
#include <disper26/api.hpp>
#include <iostream>

int main() {
    using namespace disper26::api;
    const auto crust = create_isotropic_parameters(3.2, 5.8, 2.7);
    const auto mantle = create_isotropic_parameters(4.5, 8.0, 3.3);
    const auto land = create_layer_cake_model({crust}, {20.0}, mantle);
    const auto r = compute_dispersion_cowling_rayleigh(land, 100.0);
    if (r.diagnostics.status == "ok")
        std::cout << r.phase_velocity << " " << r.group_velocity << "\n";
    else
        std::cerr << r.diagnostics.missing_reason << "\n";
}
```

`model` と `period`（秒）に続く引数の既定値は `reference_mode=0`、
`gravity=9.80665e-3` km/s²（下向き）、`region="solid"`。
`region` は背景重力を入れる領域を指定する。どの指定でも全層を波動計算に含める。

| `region` | 海域で重力を入れる領域 | 陸域で重力を入れる領域 |
|---|---|---|
| `"solid"` | 半無限層を含む全固体層 | 全固体層 |
| `"fluid"` | 海水層のみ | なし。`diagnostics.messages` に警告を記録 |
| `"all"` | 海水層と全固体層 | `"solid"` と同じ |

Python では `model` に続く引数をキーワードで指定する。次の例では海陸のモデルを
同じループで処理し、海水だけに背景重力を入れる。

```python
import disper26 as d26

water = d26.create_fluid_parameters(1.5, 1.03)
crust = d26.create_isotropic_parameters(3.2, 5.8, 2.7)
mantle = d26.create_isotropic_parameters(4.5, 8.0, 3.3)
sea = d26.create_layer_cake_model([water, crust], [3.0, 20.0], mantle)
land = d26.create_layer_cake_model([crust], [20.0], mantle)

for model in (sea, land):
    r = d26.compute_dispersion_cowling_rayleigh(model, period=100.0, region="fluid")
    if r.diagnostics.status == "ok":
        print(r.phase_velocity, r.group_velocity)
    else:
        print(r.diagnostics.missing_reason)
    print(r.diagnostics.messages)
```

海域では重力を入れた海水と重力なしの固体を連成し、陸域では重力なしの自由表面問題を解く。
指定値は `gravity` と `region` に残る。陸域の警告は診断メッセージに残し、
Python の `ConvergenceWarning` は出さない。計算に成功すれば `status="ok"`、
解を確定できなければ `"missing"` となる。海水の重力による変化を調べる場合は、
重力ゼロでも直接計算し、両方の計算が成功したときだけ差を取る。
各領域について個別に解く必要があり、領域別の変化量の和は全領域の変化量と一致するとは限らない。

入力は重力を設定していない平面 Layer-cake モデルとし、重力の倍率は既定の
`gravity_internal_scale=1` と `gravity_surface_scale=0` を使う。
ほかの倍率では `unsupported` となる。指定領域では `gravity` が一定なので、
直接計算では重力加速度の深さによる変化は表せない。
計算にはモデルのコピーを使う。固体半無限層のみ、等方・安定な VTI 固体の混在、
表面に同一物性の音響流体層が複数ある場合にも対応する。直接法では各有限固体層を
[層全厚の伝播式](../docs/compound_matrix.md#3-whole-layer-cowling-propagation)で一度に扱い、
再分割や再試行は行わない。先に行う重力なしのモード計数では層内を分割することがある。

球面モデルは Rayleigh 波用に明示的に平坦化し、変換後の座標で重力を与える。
海水の一様性は **平坦化後** に確認する。変換前に同じ物性を与えた複数の海水層でも、
深さによって変換後の物性が異なる場合がある。`spherical_cps` 由来でも両速度は平面モデルの値で、
CPS の速度補正は行わない。`CowlingRayleighResult` に `apply_cps_spherical_correction` は適用できない。
Q 補正済みのモデルは補正時の周期でのみ評価できる。自己重力と海洋外部重力波は対象外。

戻り値の `CowlingRayleighResult` は指定した `period`、`reference_mode`、`gravity`、
`region` を保持する。後続の計算で保存解 `ModeSolution` として使うことはできない。

- `reference_mode` は **重力なしの基準解** のモード番号（0 始まり）。
  計算成功時の `reference_phase_velocity` と `reference_mode_verified` はこの解に対する値。
  近傍の基準モードを検査して局所探索する。重力を入れた根のモード番号や異なる呼び出し間の
  分枝の連続性は保証しない。重力ゼロでも `diagnostics.mode_verified` は偽のままとなる。
- `phase_velocity` と符号付きの `group_velocity` は km/s。上の C++ の例では約 4.05484 と 3.98238。
  `residual` は正規化した分散関数の絶対値。`local_evaluations` は局所探索での分散関数の
  評価回数で、基準解探索と最後の自動微分は含まない。基準解探索でのモード計数回数は
  `diagnostics.mode_count_evaluations` に記録されず、既定値の 0 から探索の負荷は判断できない。
  診断値は `method="cowling_local"`、
  `convergence="not_evaluated"`。残差から速度誤差を推定することはできない。
- `status="missing"` では基準位相速度、直接計算の両速度と残差を NaN、両方のモード確認
  フラグを偽とし、評価回数は保持する。`diagnostics.messages` と `diagnostics.missing_reason` を参照する。

| `missing_reason` | 意味 |
|---|---|
| `reference_not_found` | 通常の探索上限までに該当する基準モードが見つからなかった |
| `reference_unverified`、`neighbor_unverified` | 基準モードまたは隣接モードを確認できなかった |
| `window_untrapped` | 探索区間の上端が半無限層の閉じ込め条件の限界に達した。根自体は閉じ込め条件を満たす可能性がある |
| `no_local_crossing` | 局所探索区間内で根を見つけられなかった |
| `ambiguous_match` | 探索区間を確保できなかった、または根を一つに絞れなかった。基準位相速度が海水の臨界速度 $g_{\mathrm{fluid}}/\omega$ 以下の場合にも起こりうる |
| `precision_unresolved` | 伝播、残差、微分のいずれかの検査に合格しなかった |

いずれも有限の重力で物理的に波が存在しないことを示すものではない。
極低速度層がある場合や分枝が接近する場合は対応付けが難しい。
[数値計算の限界](../docs/compound_matrix.md#32-numerical-limits)も参照。
次の場合、Python では `disper26.Error` が発生する。`code` で原因を区別できる。

- `invalid_argument` は重力設定済みの物性、不安定な VTI 固体、音響流体の条件を満たさない海水を示す。
- `unsupported` は GRID、球面、埋没流体、成層した海水など対象外のモデルを示す。
- `numerical_failure` は予期しない数値計算の失敗を示す。

例えば、極端に小さな正の重力加速度は半無限層の計算でスケーリングすると
浮動小数点の正規化数の範囲を下回ることがある。重力なしの計算には `gravity=0` を使う。

C++ と Python の `get_capabilities` では `dispersion_cowling_rayleigh` の手法を
`cowling_local` と表示する。`supported=True` はモデル構造が対応範囲に入ることを示す。
指定した周期、基準モード、重力によっては `missing` となる。C と Fortran の一覧には含めない。

## C++・C・Fortran

### 各言語からの EFT の利用

- C++ では `Geometry{"spherical_cps"}`、`earth_flattening_transformation(model, "Love")`、
  `apply_cps_spherical_correction(solution)` を使う。補正には `DispersionCurve` も渡せる。
  `model.data().eft` と `solution.eft()` で設定を確認する。
- C は `d26_api_default_geometry(&g)` で `d26_api_geometry g` を初期化し、`g.kind` に
  `D26_API_SPHERICAL_BA97`、`D26_API_SPHERICAL_CPS`、`D26_API_SPHERICAL_BA97_LEGACY` のいずれかを指定する。
  自動選択には `g.flattening_exponent` の NaN を維持する。ゼロ初期化すると $e=0$ に固定される。
  波種を渡す場合は `d26_api_earth_flattening_transformation_for_wave` を使う。従来の関数は波種非依存の指定で使える。
  `d26_api_apply_cps_spherical_correction` と `d26_api_apply_cps_spherical_correction_curve` は
  新しいハンドルを返す。`d26_api_model_info` と `d26_api_solution_info` では
  `eft.policy` と `eft.wave` は文字列、残りの `eft.*` はスカラーで取得する。
- Fortran は `model_geometry` の `geometry%kind='spherical_cps'` を指定し、自動選択には
  `geometry%flattening_exponent` を未割り付けのままにする。
  `call earth_flattening_transformation(earth,flat,status,wave='Love')` で変換し、
  解または曲線を `call apply_cps_spherical_correction(input,output,status)` で補正する。
  `call solution%info(info,status)` の後に `call info%scalar('eft.q',q,status)` で密度指数を取得する。
  呼び出しごとにステータスを確認する。

### 各言語の例

C11 と Fortran の二層モデル計算は[インストールガイド](../docs/install.md#install-and-use-the-native-libraries)のコマンドで実行できます。

C++ は `#include <disper26/api.hpp>` を使う。`add_subdirectory` で取り込むと CMake ターゲット `disper26::api` をリンクできる。
APIの公開ヘッダーにEigen・Python依存はない。従来の実装ライブラリ
`disper26_lib` と同時にリンクする必要はない。

```cpp
#include <disper26/api.hpp>
int main() {
    namespace d26 = disper26::api;
    d26::MaterialArrays parameters;
    parameters.vs = std::vector<double>{3.0, 4.5};
    parameters.vp = std::vector<double>{5.2, 8.0};
    parameters.rho = std::vector<double>{2.5, 3.3};
    auto model = d26::create_model({0.0, 10.0}, "layer_cake", parameters);
    auto solution = d26::compute_dispersion(model, 5.0);
    auto kernels = d26::compute_kernels(solution, "velocity_iso");
    return kernels.parameters.empty();
}
```

Cは `api_c.h` の `d26_api_*` を使用する。`d26_api_create_model` は深度列と
「成分×点」の列優先物性行列を受け取る。指定できる `parameterization` は次の3通りで、成分順は
`isotropic`: Vs,Vp,Rho、`velocity_vti`: rho,vph,vpv,vsh,vsv,eta、
`stiffness`: A,C,F,L,N,Rho。LayerCakeの補間引数はNULLとする。結果フィールドを列挙し、必要サイズを
照会してからバッファへコピーできる。複素数は実部・虚部の別配列。エラー文字列は
呼び出し側のバッファに入り、グローバル状態を使わない。戻り値の成功と数値収束は
別であり、成功時にも結果の診断を確認する。

Fortran では `use disper26_api` と CMake ターゲット `disper26::fortran` を使う。
モデル・解・結果は派生型で、各演算に `status` を渡す。C++/C/Pythonの添字は0始まり、
Fortran の配列・曲線解・パラメータ・界面・ノードの添字は1始まりである。
モード番号、細分化レベル、`capability.0.operation` などの生のフィールド名は全言語で0始まり。
ハンドルやそれを成分に持つ型は代入でコピーする。allocatable 変数は領域を確保してから
代入する。`allocate(copy, source=original)` では参照カウント用の代入手続きが呼ばれない。
構築例は `call create_model(depths, "layer_cake", model_out, status, vs=vs, vp=vp, rho=rho)`。
GRIDでは `interpolation="stiffness"` または `"velocity"` を追加する。
使用例と代入・寿命の検証は [Fortran の回帰テスト](../tests/test_api_fortran.f90)を参照。

<a id="fortran-lowlevel"></a>

### Fortran の低水準 API

同じ CMake ターゲットにリンクし、`use disper26_lowlevel` で従来の `use disper26` と
同じ平面モデル用の手続きを利用できる。両モジュールは物性型 `physical_parameters`、
根探索、群速度、H/V、GRID 分散計算、整数のステータスコードを共有する。
高水準側は `material` と `api_status` を使う。同名のコンストラクターを併用する例では、
低水準側の関数を手元で `make_layer` と改名し、高水準側のサブルーチン名をそのまま使う。

```fortran
use disper26_api, only: material, api_status, create_isotropic_parameters
use disper26_lowlevel, only: c_double, physical_parameters, make_layer => create_isotropic_parameters
implicit none
type(material) :: solid
type(api_status) :: status
type(physical_parameters) :: layer
layer = make_layer(3.2_c_double, 5.8_c_double, 2.6_c_double)
call create_isotropic_parameters(3.2_c_double, 5.8_c_double, 2.6_c_double, solid, status)
```

[併用テスト](../tests/test_fortran_lowlevel.f90)では、新旧の低水準モジュール間で
物性を受け渡し、角周波数（rad/s）を指定して根探索の結果を照合している。

## 実装と検証

`api_backend.hpp` は既存の Python バインディングから移設した計算アダプターを含む。
[共通部分](../src/core/) はモデルの準備、解の保持、保存した根の検証、診断を担う。
`api_impl.hpp` と `api_related_impl.hpp` は要求に応じて
[P-SV](../src/psv/) と [SH](../src/sh/) の計算を呼び分ける。
[数値積分による重力補正](../src/gravity/correction.hpp)と[解析的な位相速度補正](../src/gravity/phase_correction.hpp)は
[基準解の検査](../src/gravity/reference.hpp)を共用する。
[直接計算](../src/gravity/cowling_dispersion.hpp)では毎回、通常の根と隣接モードを調べる。
`api_python.hpp` と `api_c.cpp` は型変換、FortranモジュールはC ABIへの委譲のみを行う。
逆解析と長周期 Taylor サロゲートは逆解析パッケージのアダプターを介して同じ数値実装を利用する。
Full AD Hessianの作業次元はスレッドごとに保持し、異なるモデルの並列計算で
干渉しないようにした。数式・演算順序は従来と同じで、並列テストは直列結果との
一致を確認する。

[READMEの検証手順](../README.md#verification)に従い、専用環境にビルド用・テスト用依存パッケージを入れ、Fortranを有効にしたターゲットを `build-native` にビルドする。以下でAPIの検証だけを実行できる。

```bash
python setup.py build_ext --inplace
python -m pytest -q tests/python/test_public_api*.py tests/python/test_model_arrays.py tests/python/test_cowling_rayleigh_api.py
(cd build-native && ctest -R 'public_api|fortran_|gravity_phase_api|cowling_rayleigh_api' --output-on-failure)
```

ネイティブ検証にはCMakeで `DISPER26_BUILD_TESTS=ON`、
`DISPER26_BUILD_FORTRAN=ON` を指定し、対応するテストターゲットをビルドする。

## 容量再利用コンテキスト

`context = disper26.create_dispersion_context()` を作り、`compute_dispersion` または
`compute_dispersion_curve` の `context=context` に渡すと作業配列の容量を再利用する。
毎回モデルから内容を作り直し、前回の根・メッシュ・予測を再利用しない。
省略時の呼び出し方と数値・診断の契約は同じ。返却済み結果は独立に所有される。
同じコンテキストの同時呼び出しは直列化する。並列計算にはworkerごとに作成する。
失敗後も再利用でき、破棄すると保持容量を解放する。

C++にはmove可能・copy不可の `DispersionContext` と追加オーバーロードを用意する。
Cは `d26_api_dispersion_context` と生成・retain/release・`*_with_context` を使う。
Fortranは `dispersion_context` と省略可能な `context` 引数を使い、代入は所有権を共有する。
既存C構造体や呼び出しシグネチャは変更しない。未生成のcontextはエラーにする。

```python
context = d26.create_dispersion_context()
first = d26.compute_dispersion_curve(model, periods=[8., 10.], context=context)
second = d26.compute_dispersion_curve(model, periods=[12., 14.], context=context)
# 2回目の計算後も、コンテキストを破棄した後も first を参照できる。
```

保持するのは各GRIDレベルの層配列、補間用配列とRomberg作業表の容量である。
大きなモデルを計算した後も容量を保持するため、不要になればcontextを破棄する。
C/C++でも実行中のcontextの破棄やmoveは行わない。Fortranの代入によるコピーは
同じcontextを共有し、独立した作業領域には別々の生成呼び出しを使う。

## 海底重力オプションの削除

海底で法線応力に未検証の跳びを加える `gravity_seabed_scale` は削除した。
低水準 Python の `create_fluid_parameters` の `seabed_scale` 引数も削除したため、
旧呼び出しでは該当キーワードまたは第6位置引数を除く。
`Material` の `gravity_seabed_scale` キーワード・第10位置引数、物性への同名フィールド設定も除く。
海底では鉛直変位 $w$ と法線応力のラグランジュ摂動 $T_{zz}$ がそれぞれ連続する。
旧値がゼロの計算の数値動作は維持し、非ゼロ値の追加ジャンプは提供しない。

C++・C・Fortran の物性型は9成分となるため、利用側も再コンパイルが必要。
C API の `model_info` の `materials` は列優先の9行配列、`halfspace` は9要素で、
順序は `rho, A, C, F, L, N, gravity, gravity_internal_scale, gravity_surface_scale`。
`gravity`、`gravity_internal_scale`、`gravity_surface_scale` の仕様は変更しない。
